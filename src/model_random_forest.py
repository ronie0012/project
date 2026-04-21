"""
Random Forest Model
Supervised classification using Random Forest with SMOTE oversampling.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib


def train_random_forest(X_train, y_train, random_state=42):
    """
    Train a Random Forest classifier with SMOTE oversampling.
    
    Args:
        X_train: Training features
        y_train: Training labels (0=Normal, 1=Pump)
        random_state: Random seed
    
    Returns:
        Trained RandomForestClassifier, fitted scaler
    """
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    # Apply SMOTE to handle class imbalance
    smote = SMOTE(random_state=random_state, sampling_strategy=0.5)
    try:
        X_resampled, y_resampled = smote.fit_resample(X_scaled, y_train)
        print(f"  SMOTE applied: {len(X_scaled)} → {len(X_resampled)} samples")
        print(f"    Normal: {(y_resampled == 0).sum()}, Pump: {(y_resampled == 1).sum()}")
    except ValueError:
        # If SMOTE fails (e.g., too few pump samples), proceed without it
        print("  SMOTE skipped (insufficient minority samples), using class_weight='balanced'")
        X_resampled, y_resampled = X_scaled, y_train
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )
    model.fit(X_resampled, y_resampled)
    
    return model, scaler


def predict_random_forest(model, scaler, X):
    """
    Predict pump events using the trained Random Forest.
    
    Args:
        model: Trained RandomForestClassifier
        scaler: Fitted StandardScaler
        X: Features to predict on
    
    Returns:
        predictions: Binary array (0=Normal, 1=Pump)
        scores: Probability scores for the Pump class [0, 1]
    """
    X_scaled = scaler.transform(X)
    
    predictions = model.predict(X_scaled)
    scores = model.predict_proba(X_scaled)[:, 1]  # Probability of Pump class
    
    return predictions, scores


def get_feature_importance(model, feature_names):
    """
    Get feature importance rankings.
    
    Args:
        model: Trained RandomForestClassifier
        feature_names: List of feature names
    
    Returns:
        DataFrame with feature importances sorted descending
    """
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).reset_index(drop=True)
    
    return importance_df


def save_model(model, scaler, output_dir='models'):
    """Save the trained model and scaler."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, 'random_forest_model.pkl'))
    joblib.dump(scaler, os.path.join(output_dir, 'random_forest_scaler.pkl'))
    print("  Random Forest model saved.")


def load_model(model_dir='models'):
    """Load a previously saved model and scaler."""
    model = joblib.load(os.path.join(model_dir, 'random_forest_model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'random_forest_scaler.pkl'))
    return model, scaler
