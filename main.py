"""
╔══════════════════════════════════════════════════════════════════╗
║  Detecting Pump-and-Dump Schemes in Cryptocurrency Markets     ║
║  Using Anomaly Detection                                        ║
║                                                                  ║
║  MLDL Mini Project                                               ║
║  Models: Isolation Forest + Autoencoder + Random Forest          ║
║  Ensemble: Weighted Soft Voting                                  ║
╚══════════════════════════════════════════════════════════════════╝

This script runs the entire pipeline end-to-end:
  1. Data Collection (real OHLCV data via yfinance)
  2. Feature Engineering (17+ features)
  3. Pump-and-Dump Labeling (domain heuristics)
  4. Model Training (3 models)
  5. Ensemble Prediction
  6. Evaluation (metrics + comparison)
  7. Visualization (7 plots)

Usage:
    python main.py
"""

import os
import sys
import time
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Import project modules
from data_collection import download_all_coins, load_all_coins
from feature_engineering import engineer_features_all_coins, FEATURE_COLUMNS
from labeling import label_dataset
from model_isolation_forest import (
    train_isolation_forest, predict_isolation_forest,
    save_model as save_if_model,
)
from model_autoencoder import (
    train_autoencoder, predict_autoencoder, compute_reconstruction_error,
    save_model as save_ae_model,
)
from model_random_forest import (
    train_random_forest, predict_random_forest, get_feature_importance,
    save_model as save_rf_model,
)
from ensemble import ensemble_predict, print_ensemble_summary
from evaluate import evaluate_all_models, print_confusion_matrices
from visualize import generate_all_plots


def main():
    """Run the complete pump-and-dump detection pipeline."""
    
    start_time = time.time()
    
    print("\n")
    print("╔" + "═" * 62 + "╗")
    print("║  PUMP-AND-DUMP DETECTION IN CRYPTOCURRENCY MARKETS          ║")
    print("║  Using Anomaly Detection — MLDL Mini Project                ║")
    print("╚" + "═" * 62 + "╝")
    print()
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 1: DATA COLLECTION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    raw_data_dir = 'data/raw'
    
    # Check if data already downloaded
    if os.path.exists(raw_data_dir) and len(os.listdir(raw_data_dir)) > 5:
        print("Found existing data. Loading from disk...")
        all_data = load_all_coins(raw_data_dir)
    else:
        all_data = download_all_coins(raw_data_dir, period='2y', interval='1d')
    
    if not all_data:
        print("ERROR: No data downloaded. Check your internet connection.")
        return
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 2: FEATURE ENGINEERING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    featured_df = engineer_features_all_coins(all_data)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 3: LABELING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    labeled_df = label_dataset(featured_df)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 4: PREPARE DATA FOR MODELING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n" + "=" * 60)
    print("STEP 4: PREPARING DATA FOR MODELING")
    print("=" * 60)
    
    # Extract features and labels
    # Use only the engineered feature columns
    available_features = [f for f in FEATURE_COLUMNS if f in labeled_df.columns]
    
    X = labeled_df[available_features].values
    y = labeled_df['label'].values
    
    # Replace any remaining NaN/Inf with 0
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Train/Test split (80/20, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # For autoencoder: extract only NORMAL training data
    X_train_normal = X_train[y_train == 0]
    
    print(f"  Total samples:      {len(X):,}")
    print(f"  Training samples:   {len(X_train):,} (Normal: {(y_train==0).sum():,}, Pump: {(y_train==1).sum():,})")
    print(f"  Test samples:       {len(X_test):,} (Normal: {(y_test==0).sum():,}, Pump: {(y_test==1).sum():,})")
    print(f"  Normal (for AE):    {len(X_train_normal):,}")
    print(f"  Features used:      {len(available_features)}")
    print("=" * 60)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 5: MODEL TRAINING
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    print("\n" + "=" * 60)
    print("STEP 5: MODEL TRAINING")
    print("=" * 60)
    
    predictions_dict = {}
    scores_dict = {}
    
    # ─── Model 1: Isolation Forest ─────────────────────────────
    print("\n  [1/3] Training Isolation Forest...")
    
    # Estimate contamination from training labels
    contamination = max((y_train == 1).mean(), 0.01)
    print(f"    Contamination (estimated): {contamination:.4f}")
    
    if_model, if_scaler = train_isolation_forest(X_train, contamination=contamination)
    if_preds, if_scores = predict_isolation_forest(if_model, if_scaler, X_test)
    
    predictions_dict['isolation_forest'] = if_preds
    scores_dict['isolation_forest'] = if_scores
    
    save_if_model(if_model, if_scaler)
    print(f"    Detected {if_preds.sum()} anomalies in test set")
    
    # ─── Model 2: Autoencoder ─────────────────────────────────
    print("\n  [2/3] Training Autoencoder (Deep Learning)...")
    print(f"    Architecture: {len(available_features)} → 64 → 32 → 16 → 8 → 16 → 32 → 64 → {len(available_features)}")
    
    ae_model, ae_scaler, ae_history = train_autoencoder(
        X_train_normal, epochs=100, batch_size=256
    )
    
    ae_preds, ae_scores, ae_threshold = predict_autoencoder(ae_model, ae_scaler, X_test)
    reconstruction_errors = compute_reconstruction_error(ae_model, ae_scaler, X_test)
    
    predictions_dict['autoencoder'] = ae_preds
    scores_dict['autoencoder'] = ae_scores
    
    save_ae_model(ae_model, ae_scaler)
    print(f"    Reconstruction error threshold: {ae_threshold:.6f}")
    print(f"    Detected {ae_preds.sum()} anomalies in test set")
    
    # ─── Model 3: Random Forest ───────────────────────────────
    print("\n  [3/3] Training Random Forest (Supervised)...")
    
    rf_model, rf_scaler = train_random_forest(X_train, y_train)
    rf_preds, rf_scores = predict_random_forest(rf_model, rf_scaler, X_test)
    
    predictions_dict['random_forest'] = rf_preds
    scores_dict['random_forest'] = rf_scores
    
    # Feature importance
    importance_df = get_feature_importance(rf_model, available_features)
    
    save_rf_model(rf_model, rf_scaler)
    print(f"    Detected {rf_preds.sum()} anomalies in test set")
    print(f"    Top 3 features: {', '.join(importance_df['feature'].head(3).tolist())}")
    
    print("\n" + "=" * 60)
    print("  All 3 models trained successfully!")
    print("=" * 60)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 5b: ENSEMBLE PREDICTION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    ensemble_preds, ensemble_scores = ensemble_predict(scores_dict)
    print_ensemble_summary(y_test, predictions_dict, ensemble_preds)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 6: EVALUATION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    metrics_dict, comparison_df = evaluate_all_models(
        y_test, predictions_dict, scores_dict,
        ensemble_preds, ensemble_scores
    )
    print_confusion_matrices(y_test, predictions_dict, ensemble_preds)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # STEP 7: VISUALIZATION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    generate_all_plots(
        labeled_df=labeled_df,
        y_true=y_test,
        predictions_dict=predictions_dict,
        scores_dict=scores_dict,
        ensemble_preds=ensemble_preds,
        ensemble_scores=ensemble_scores,
        reconstruction_errors=reconstruction_errors,
        ae_threshold=ae_threshold,
        importance_df=importance_df,
        comparison_df=comparison_df,
        output_dir='outputs',
    )
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # SAVE RESULTS
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    os.makedirs('outputs', exist_ok=True)
    comparison_df.to_csv('outputs/model_comparison.csv', index=False)
    importance_df.to_csv('outputs/feature_importance.csv', index=False)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # FINAL SUMMARY
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    
    elapsed = time.time() - start_time
    
    print("\n")
    print("╔" + "═" * 62 + "╗")
    print("║                     FINAL RESULTS                            ║")
    print("╠" + "═" * 62 + "╣")
    
    ensemble_metrics = metrics_dict['ensemble']
    print(f"║  Ensemble Accuracy:   {ensemble_metrics['accuracy']:.4f}                              ║")
    print(f"║  Ensemble Precision:  {ensemble_metrics['precision']:.4f}                              ║")
    print(f"║  Ensemble Recall:     {ensemble_metrics['recall']:.4f}                              ║")
    print(f"║  Ensemble F1-Score:   {ensemble_metrics['f1_score']:.4f}                              ║")
    auc_val = ensemble_metrics.get('auc_roc', 0)
    print(f"║  Ensemble AUC-ROC:    {auc_val:.4f}                              ║")
    print("╠" + "═" * 62 + "╣")
    print(f"║  Total coins analyzed: {len(all_data):>2}                                      ║")
    print(f"║  Total data points:   {len(X):>6,}                                  ║")
    print(f"║  Pump events found:   {(y==1).sum():>6,}                                  ║")
    print(f"║  Models trained:      3 (IsolationForest + Autoencoder + RF) ║")
    print(f"║  Execution time:      {elapsed:.1f}s                                  ║")
    print("╠" + "═" * 62 + "╣")
    print("║  Output files saved to: outputs/                             ║")
    print("║  Models saved to:       models/                              ║")
    print("╚" + "═" * 62 + "╝")
    print()


if __name__ == '__main__':
    main()
