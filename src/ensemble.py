"""
Ensemble Module
Combines predictions from Isolation Forest, Autoencoder, and Random Forest
using weighted soft voting for final pump-and-dump detection.
"""

import numpy as np
import pandas as pd


# Default weights for each model in the ensemble
DEFAULT_WEIGHTS = {
    'isolation_forest': 0.30,
    'autoencoder': 0.35,
    'random_forest': 0.35,
}


def ensemble_predict(scores_dict, weights=None, threshold=0.5):
    """
    Combine anomaly scores from multiple models using weighted averaging.
    
    Args:
        scores_dict: Dict mapping model_name -> anomaly_scores (numpy array)
                     Each score should be in [0, 1] where 1 = most anomalous
        weights: Dict mapping model_name -> weight. If None, uses DEFAULT_WEIGHTS
        threshold: Decision threshold for final binary prediction
    
    Returns:
        final_predictions: Binary array (0=Normal, 1=Pump)
        ensemble_scores: Weighted average scores [0, 1]
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS
    
    # Normalize weights to sum to 1
    total_weight = sum(weights[k] for k in scores_dict.keys())
    
    # Compute weighted average
    ensemble_scores = np.zeros(len(next(iter(scores_dict.values()))))
    
    for model_name, scores in scores_dict.items():
        w = weights.get(model_name, 1.0 / len(scores_dict))
        ensemble_scores += (w / total_weight) * scores
    
    # Apply threshold
    final_predictions = (ensemble_scores >= threshold).astype(int)
    
    return final_predictions, ensemble_scores


def create_results_dataframe(index, labels, predictions_dict, scores_dict,
                              ensemble_preds, ensemble_scores):
    """
    Create a comprehensive results DataFrame.
    
    Args:
        index: DataFrame index (datetime)
        labels: True labels
        predictions_dict: Dict mapping model_name -> binary predictions
        scores_dict: Dict mapping model_name -> anomaly scores
        ensemble_preds: Final ensemble binary predictions
        ensemble_scores: Final ensemble scores
    
    Returns:
        DataFrame with all predictions, scores, and labels
    """
    results = pd.DataFrame(index=index)
    results['true_label'] = labels
    
    for model_name, preds in predictions_dict.items():
        results[f'{model_name}_pred'] = preds
    
    for model_name, scores in scores_dict.items():
        results[f'{model_name}_score'] = scores
    
    results['ensemble_pred'] = ensemble_preds
    results['ensemble_score'] = ensemble_scores
    
    return results


def print_ensemble_summary(labels, predictions_dict, ensemble_preds):
    """
    Print a summary comparing individual models to ensemble.
    """
    print("\n" + "=" * 60)
    print("ENSEMBLE PREDICTION SUMMARY")
    print("=" * 60)
    
    total = len(labels)
    actual_pumps = (labels == 1).sum()
    
    print(f"  Total samples:  {total:,}")
    print(f"  Actual pumps:   {actual_pumps:,}")
    print("-" * 60)
    
    for name, preds in predictions_dict.items():
        detected = (preds == 1).sum()
        correct = ((preds == 1) & (labels == 1)).sum()
        print(f"  {name:>20}: detected {detected:>5} anomalies, "
              f"{correct:>4} correct pumps")
    
    ensemble_detected = (ensemble_preds == 1).sum()
    ensemble_correct = ((ensemble_preds == 1) & (labels == 1)).sum()
    print(f"  {'ENSEMBLE':>20}: detected {ensemble_detected:>5} anomalies, "
          f"{ensemble_correct:>4} correct pumps")
    print("=" * 60)
