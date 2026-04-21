"""
Visualization Module
Generates comprehensive plots for the pump-and-dump detection project.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix

# Set global style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')

COLORS = {
    'normal': '#2ecc71',
    'pump': '#e74c3c',
    'isolation_forest': '#3498db',
    'autoencoder': '#e67e22',
    'random_forest': '#9b59b6',
    'ensemble': '#1abc9c',
}


def plot_price_with_pumps(df, coin_name, output_dir='outputs'):
    """
    Plot 1: Price time-series with detected pump events highlighted.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    coin_data = df[df['coin'] == coin_name].copy() if 'coin' in df.columns else df.copy()
    
    if len(coin_data) == 0:
        return
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True,
                                     gridspec_kw={'height_ratios': [3, 1]})
    fig.suptitle(f'Pump-and-Dump Detection: {coin_name}', fontsize=16, fontweight='bold')
    
    # Price plot
    ax1.plot(coin_data.index, coin_data['close'], color='#2c3e50', linewidth=0.8,
             label='Close Price', alpha=0.9)
    
    # Highlight pump events
    if 'label' in coin_data.columns:
        pumps = coin_data[coin_data['label'] == 1]
        if len(pumps) > 0:
            ax1.scatter(pumps.index, pumps['close'], color=COLORS['pump'],
                       s=40, zorder=5, label=f'Pump Events ({len(pumps)})',
                       marker='^', edgecolors='darkred', linewidth=0.5)
    
    ax1.set_ylabel('Price (USD)', fontsize=12)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.set_title('Price Chart with Detected Pump Events', fontsize=13)
    
    # Volume plot
    if 'volume' in coin_data.columns:
        colors = [COLORS['pump'] if l == 1 else '#7f8c8d'
                  for l in coin_data.get('label', [0]*len(coin_data))]
        ax2.bar(coin_data.index, coin_data['volume'], color=colors, alpha=0.6, width=1.5)
        ax2.set_ylabel('Volume', fontsize=12)
        ax2.set_title('Trading Volume (Red = Pump Events)', fontsize=13)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, f'pump_detection_{coin_name}.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def plot_reconstruction_error(reconstruction_errors, labels, threshold, output_dir='outputs'):
    """
    Plot 3: Autoencoder reconstruction error distribution.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Autoencoder Reconstruction Error Analysis', fontsize=16, fontweight='bold')
    
    # Distribution plot
    normal_errors = reconstruction_errors[labels == 0]
    pump_errors = reconstruction_errors[labels == 1]
    
    ax1.hist(normal_errors, bins=80, alpha=0.7, color=COLORS['normal'],
             label=f'Normal (n={len(normal_errors):,})', density=True)
    if len(pump_errors) > 0:
        ax1.hist(pump_errors, bins=40, alpha=0.7, color=COLORS['pump'],
                 label=f'Pump (n={len(pump_errors):,})', density=True)
    ax1.axvline(threshold, color='#e74c3c', linestyle='--', linewidth=2,
                label=f'Threshold = {threshold:.4f}')
    ax1.set_xlabel('Reconstruction Error (MSE)', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title('Error Distribution', fontsize=13)
    ax1.legend(fontsize=10)
    
    # Timeline plot
    ax2.scatter(range(len(reconstruction_errors)), reconstruction_errors,
                c=[COLORS['pump'] if l == 1 else COLORS['normal'] for l in labels],
                s=2, alpha=0.4)
    ax2.axhline(threshold, color='#e74c3c', linestyle='--', linewidth=2,
                label=f'Threshold = {threshold:.4f}')
    ax2.set_xlabel('Sample Index', fontsize=12)
    ax2.set_ylabel('Reconstruction Error', fontsize=12)
    ax2.set_title('Error Over Time', fontsize=13)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'autoencoder_reconstruction_error.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def plot_confusion_matrices(y_true, predictions_dict, ensemble_preds, output_dir='outputs'):
    """
    Plot 4: Confusion matrices for all models side by side.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    all_models = {**predictions_dict, 'ensemble': ensemble_preds}
    n_models = len(all_models)
    
    fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
    fig.suptitle('Confusion Matrices — All Models', fontsize=16, fontweight='bold')
    
    if n_models == 1:
        axes = [axes]
    
    for ax, (model_name, preds) in zip(axes, all_models.items()):
        cm = confusion_matrix(y_true, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Normal', 'Pump'],
                    yticklabels=['Normal', 'Pump'],
                    annot_kws={'size': 14})
        title = model_name.replace('_', ' ').title()
        if model_name == 'ensemble':
            title = '★ ENSEMBLE'
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Predicted', fontsize=11)
        ax.set_ylabel('Actual', fontsize=11)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'confusion_matrices.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def plot_roc_curves(y_true, scores_dict, ensemble_scores, output_dir='outputs'):
    """
    Plot 5: ROC curves for all models overlaid.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title('ROC Curves — Model Comparison', fontsize=16, fontweight='bold')
    
    model_colors = {
        'isolation_forest': COLORS['isolation_forest'],
        'autoencoder': COLORS['autoencoder'],
        'random_forest': COLORS['random_forest'],
    }
    
    # Individual models
    for model_name, scores in scores_dict.items():
        try:
            fpr, tpr, _ = roc_curve(y_true, scores)
            roc_auc = auc(fpr, tpr)
            color = model_colors.get(model_name, '#95a5a6')
            label = f"{model_name.replace('_', ' ').title()} (AUC = {roc_auc:.4f})"
            ax.plot(fpr, tpr, color=color, linewidth=2, label=label)
        except ValueError:
            pass
    
    # Ensemble
    try:
        fpr, tpr, _ = roc_curve(y_true, ensemble_scores)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=COLORS['ensemble'], linewidth=3, linestyle='-',
                label=f"★ Ensemble (AUC = {roc_auc:.4f})")
    except ValueError:
        pass
    
    # Diagonal
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5, label='Random (AUC = 0.5)')
    
    ax.set_xlabel('False Positive Rate', fontsize=13)
    ax.set_ylabel('True Positive Rate', fontsize=13)
    ax.legend(loc='lower right', fontsize=11)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'roc_curves.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def plot_feature_importance(importance_df, output_dir='outputs', top_n=15):
    """
    Plot 6: Feature importance from Random Forest.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    top_features = importance_df.head(top_n)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_title('Feature Importance — Random Forest', fontsize=16, fontweight='bold')
    
    colors = sns.color_palette('viridis', n_colors=len(top_features))
    bars = ax.barh(range(len(top_features)), top_features['importance'].values,
                   color=colors, edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features['feature'].values, fontsize=11)
    ax.set_xlabel('Importance Score', fontsize=13)
    ax.invert_yaxis()
    
    # Add value labels
    for bar, val in zip(bars, top_features['importance'].values):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=10)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'feature_importance.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def plot_model_comparison(comparison_df, output_dir='outputs'):
    """
    Plot 7: Model comparison bar chart.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set_title('Model Performance Comparison', fontsize=16, fontweight='bold')
    
    metric_cols = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    models = comparison_df['Model'].values
    
    x = np.arange(len(models))
    width = 0.18
    
    metric_colors = ['#3498db', '#e67e22', '#2ecc71', '#e74c3c']
    
    for i, (col, color) in enumerate(zip(metric_cols, metric_colors)):
        values = pd.to_numeric(comparison_df[col], errors='coerce').fillna(0).values
        bars = ax.bar(x + i * width, values, width, label=col, color=color,
                      edgecolor='white', linewidth=0.5)
        # Add value labels on bars
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8, rotation=45)
    
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score', fontsize=13)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    filepath = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filepath}")


def generate_all_plots(labeled_df, y_true, predictions_dict, scores_dict,
                        ensemble_preds, ensemble_scores,
                        reconstruction_errors, ae_threshold,
                        importance_df, comparison_df,
                        output_dir='outputs'):
    """
    Generate all visualization plots.
    """
    print("\n" + "=" * 60)
    print("STEP 7: GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    # Plot 1 & 2: Price charts with pumps for select coins
    highlight_coins = ['DOGE', 'SHIB', 'XRP', 'BTC']
    for coin in highlight_coins:
        if coin in labeled_df['coin'].unique():
            plot_price_with_pumps(labeled_df, coin, output_dir)
    
    # Plot 3: Autoencoder reconstruction error
    plot_reconstruction_error(reconstruction_errors, y_true, ae_threshold, output_dir)
    
    # Plot 4: Confusion matrices
    plot_confusion_matrices(y_true, predictions_dict, ensemble_preds, output_dir)
    
    # Plot 5: ROC curves
    plot_roc_curves(y_true, scores_dict, ensemble_scores, output_dir)
    
    # Plot 6: Feature importance
    plot_feature_importance(importance_df, output_dir)
    
    # Plot 7: Model comparison
    plot_model_comparison(comparison_df, output_dir)
    
    print("-" * 60)
    print(f"All plots saved to: {os.path.abspath(output_dir)}")
    print("=" * 60)
