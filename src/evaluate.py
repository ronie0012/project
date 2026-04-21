"""
Evaluation Module
Computes classification metrics for all models and the ensemble.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


def compute_metrics(y_true, y_pred, y_scores=None):
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True binary labels
        y_pred: Predicted binary labels
        y_scores: Anomaly scores (for AUC-ROC). Optional.
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0),
    }
    
    if y_scores is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(y_true, y_scores)
        except ValueError:
            metrics['auc_roc'] = 0.0  # If only one class present
    
    metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
    
    return metrics


def evaluate_all_models(y_true, predictions_dict, scores_dict,
                         ensemble_preds, ensemble_scores):
    """
    Evaluate all models and the ensemble, returning a comparison table.
    
    Args:
        y_true: True labels
        predictions_dict: Dict of model_name -> predictions
        scores_dict: Dict of model_name -> anomaly scores
        ensemble_preds: Ensemble predictions
        ensemble_scores: Ensemble scores
    
    Returns:
        metrics_dict: Dict of model_name -> metrics dict
        comparison_df: DataFrame comparing all models
    """
    print("\n" + "=" * 60)
    print("STEP 6: MODEL EVALUATION")
    print("=" * 60)
    
    metrics_dict = {}
    comparison_rows = []
    
    # Evaluate each individual model
    for model_name in predictions_dict:
        preds = predictions_dict[model_name]
        scores = scores_dict.get(model_name)
        
        metrics = compute_metrics(y_true, preds, scores)
        metrics_dict[model_name] = metrics
        
        comparison_rows.append({
            'Model': model_name.replace('_', ' ').title(),
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1-Score': f"{metrics['f1_score']:.4f}",
            'AUC-ROC': f"{metrics.get('auc_roc', 'N/A'):.4f}" if isinstance(metrics.get('auc_roc'), float) else 'N/A',
        })
    
    # Evaluate ensemble
    ensemble_metrics = compute_metrics(y_true, ensemble_preds, ensemble_scores)
    metrics_dict['ensemble'] = ensemble_metrics
    
    comparison_rows.append({
        'Model': '★ ENSEMBLE',
        'Accuracy': f"{ensemble_metrics['accuracy']:.4f}",
        'Precision': f"{ensemble_metrics['precision']:.4f}",
        'Recall': f"{ensemble_metrics['recall']:.4f}",
        'F1-Score': f"{ensemble_metrics['f1_score']:.4f}",
        'AUC-ROC': f"{ensemble_metrics.get('auc_roc', 'N/A'):.4f}" if isinstance(ensemble_metrics.get('auc_roc'), float) else 'N/A',
    })
    
    comparison_df = pd.DataFrame(comparison_rows)
    
    # Print comparison table
    print("\n  MODEL COMPARISON:")
    print("-" * 80)
    print(comparison_df.to_string(index=False))
    print("-" * 80)
    
    # Print detailed classification report for ensemble
    print("\n  ENSEMBLE CLASSIFICATION REPORT:")
    print("-" * 60)
    print(classification_report(y_true, ensemble_preds,
                                  target_names=['Normal', 'Pump'],
                                  zero_division=0))
    print("=" * 60)
    
    return metrics_dict, comparison_df


def print_confusion_matrices(y_true, predictions_dict, ensemble_preds):
    """
    Print confusion matrices for all models.
    """
    print("\n  CONFUSION MATRICES:")
    print("-" * 60)
    
    all_preds = {**predictions_dict, 'ensemble': ensemble_preds}
    
    for model_name, preds in all_preds.items():
        cm = confusion_matrix(y_true, preds)
        print(f"\n  {model_name.replace('_', ' ').title()}:")
        print(f"    TN={cm[0][0]:>6}  FP={cm[0][1]:>6}")
        print(f"    FN={cm[1][0]:>6}  TP={cm[1][1]:>6}")
    
    print("-" * 60)
