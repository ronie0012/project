# Detecting Pump-and-Dump Schemes in Cryptocurrency Markets Using Anomaly Detection

## MLDL Mini Project

> **An end-to-end machine learning & deep learning pipeline** that detects pump-and-dump manipulation schemes in cryptocurrency markets using an ensemble of Isolation Forest, Autoencoder, and Random Forest.

---

## 📋 Project Overview

Pump-and-dump (P&D) schemes are a form of market manipulation where the price of a cryptocurrency is artificially inflated ("pumped") through coordinated buying and misleading promotion, followed by a rapid sell-off ("dump") that leaves unsuspecting buyers with significant losses.

This project uses **anomaly detection** to identify these events by analyzing real historical market data from 20 cryptocurrencies.

### Models Used
| # | Model | Type | Purpose |
|---|-------|------|---------|
| 1 | **Isolation Forest** | Unsupervised ML | Detects anomalies by isolating outlier data points |
| 2 | **Autoencoder** | Deep Learning | Learns normal patterns; flags high reconstruction errors |
| 3 | **Random Forest** | Supervised ML | Classifies events using labeled data with SMOTE oversampling |
| 4 | **Ensemble** | Weighted Voting | Combines all 3 models for robust final prediction |

### Features Engineered (17+)
- **Price**: change %, velocity, acceleration, log returns
- **Volume**: ratio, Z-score, EWMA ratio, change %
- **Volatility**: rolling std, Bollinger Bands (upper, lower, width, position)
- **Technical**: RSI, MACD, MACD signal, MACD diff
- **Spread**: high-low spread, open-close spread

---

## 🚀 How to Run This Project (Step-by-Step)

### Prerequisites
- **Python 3.9+** installed ([Download Python](https://www.python.org/downloads/))
- **pip** (comes with Python)
- **Internet connection** (to download cryptocurrency data)

### Step 1: Open Terminal / Command Prompt
```
Win + R → type "cmd" → Enter
```
Or open PowerShell / Windows Terminal.

### Step 2: Navigate to the Project Directory
```bash
cd d:\MLDL_Mini_Project
```

### Step 3: (Recommended) Create a Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate
```

### Step 4: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 5: Run the Project
```bash
python main.py
```

This single command will:
1. ✅ Download real OHLCV data for 20 cryptocurrencies (via Yahoo Finance)
2. ✅ Engineer 17+ market microstructure features
3. ✅ Label potential pump-and-dump events using domain heuristics
4. ✅ Train 3 models (Isolation Forest, Autoencoder, Random Forest)
5. ✅ Generate ensemble predictions
6. ✅ Evaluate all models with comprehensive metrics
7. ✅ Save 7+ professional plots to `outputs/`

### Step 6: View Results
After running, check:
- **`outputs/`** — Contains all plots and metrics:
  - `pump_detection_DOGE.png` — Price chart with pump events
  - `pump_detection_SHIB.png` — Price chart with pump events
  - `autoencoder_reconstruction_error.png` — AE error distribution
  - `confusion_matrices.png` — Side-by-side confusion matrices
  - `roc_curves.png` — ROC curves for all models
  - `feature_importance.png` — Random Forest feature rankings
  - `model_comparison.png` — Bar chart comparing all models
  - `model_comparison.csv` — Metrics table
- **`models/`** — Saved model files (can be reloaded for inference)
- **`data/`** — Downloaded and processed datasets

---

## 📁 Project Structure
```
MLDL_Mini_Project/
├── data/
│   ├── raw/              # Raw OHLCV CSVs per coin (auto-downloaded)
│   └── processed/        # Feature-engineered & labeled dataset
├── models/               # Saved trained models
├── outputs/              # Plots, charts, metrics
├── src/
│   ├── data_collection.py       # Downloads real crypto data via yfinance
│   ├── feature_engineering.py   # Computes 17+ features
│   ├── labeling.py              # Applies P&D heuristic labels
│   ├── model_isolation_forest.py # Isolation Forest model
│   ├── model_autoencoder.py     # Autoencoder (Keras/TensorFlow)
│   ├── model_random_forest.py   # Random Forest classifier
│   ├── ensemble.py              # Weighted ensemble voting
│   ├── evaluate.py              # Metrics computation
│   └── visualize.py             # All plots and visualizations
├── main.py               # ★ Single entry point — runs everything
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## 📊 Labeling Strategy

Since there is no single perfect publicly available dataset with pre-labeled pump-and-dump events, this project uses a **domain-heuristic labeling approach** validated in academic research:

A data point is labeled as **PUMP** if **both** conditions are met simultaneously:
1. **Price Spike**: `|price_change_pct| > 2 × rolling_std(price_change_pct, 24 periods)`
2. **Volume Spike**: `volume_ratio > 3× rolling_mean_volume(24 periods)`

This approach is consistent with:
- La Morgia et al. (2020) — *Pump and Dumps in the Bitcoin Era*
- Kamps & Kleinberg (2018) — *To the Moon: Defining and Detecting Cryptocurrency Pump-and-Dumps*

---

## 🧪 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correctness |
| **Precision** | Of predicted pumps, how many were real? |
| **Recall** | Of actual pumps, how many were detected? |
| **F1-Score** | Harmonic mean of precision and recall |
| **AUC-ROC** | Area under the ROC curve (discrimination ability) |
| **Confusion Matrix** | Detailed TP/FP/TN/FN breakdown |

---

## ⚙️ Technologies Used

| Technology | Purpose |
|-----------|---------|
| Python 3.9+ | Programming language |
| yfinance | Real crypto data download |
| pandas / numpy | Data manipulation |
| scikit-learn | ML models & evaluation |
| PyTorch | Deep learning (Autoencoder) |
| imbalanced-learn | SMOTE oversampling |
| ta | Technical analysis indicators |
| matplotlib / seaborn | Visualizations |

---

## 📚 References

1. La Morgia, M., et al. (2020). "Pump and Dumps in the Bitcoin Era: Real Time Detection of Cryptocurrency Market Manipulations." *arXiv:2005.06610*
2. Kamps, J., & Kleinberg, B. (2018). "To the Moon: Defining and Detecting Cryptocurrency Pump-and-Dumps." *Crime Science, 7(1), 18*
3. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). "Isolation Forest." *ICDM 2008*

---

## 👤 Author

MLDL Mini Project — Cryptocurrency Pump-and-Dump Detection
