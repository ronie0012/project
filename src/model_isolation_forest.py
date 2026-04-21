"""
Isolation Forest Model
Unsupervised anomaly detection using Isolation Forest from scikit-learn.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib


def train_isolation_forest(X_train, contamination=0.05, random_state=42):
    """
    Train an Isolation Forest model.
    
    Args:
        X_train: Training features (numpy array or DataFrame)
        contamination: Expected proportion of outliers (pumps)
        random_state: Random seed for reproducibility
    
    Returns:
        Trained IsolationForest model, fitted scaler
    """
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    
    # Train Isolation Forest
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_samples='auto',
        max_features=1.0,
        bootstrap=False,
        random_state=random_state,
        n_jobs=-1,
        verbose=0,
    )
    model.fit(X_scaled)
    
    return model, scaler


def predict_isolation_forest(model, scaler, X):
    """
    Predict anomalies using the trained Isolation Forest.
    
    Args:
        model: Trained IsolationForest model
        scaler: Fitted StandardScaler
        X: Features to predict on
    
    Returns:
        predictions: Binary array (0=Normal, 1=Anomaly/Pump)
        scores: Anomaly scores (lower = more anomalous)
    """
    X_scaled = scaler.transform(X)
    
    # Isolation Forest returns -1 for anomalies, 1 for normal
    raw_preds = model.predict(X_scaled)
    predictions = np.where(raw_preds == -1, 1, 0)  # Convert to 0/1
    
    # Anomaly scores (negative = more anomalous)
    scores = model.decision_function(X_scaled)
    # Normalize scores to [0, 1] where 1 = most anomalous
    scores_normalized = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
    
    return predictions, scores_normalized


def save_model(model, scaler, output_dir='models'):
    """Save the trained model and scaler."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model, os.path.join(output_dir, 'isolation_forest_model.pkl'))
    joblib.dump(scaler, os.path.join(output_dir, 'isolation_forest_scaler.pkl'))
    print("  Isolation Forest model saved.")


def load_model(model_dir='models'):
    """Load a previously saved model and scaler."""
    model = joblib.load(os.path.join(model_dir, 'isolation_forest_model.pkl'))
    scaler = joblib.load(os.path.join(model_dir, 'isolation_forest_scaler.pkl'))
    return model, scaler
