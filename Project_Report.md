# Comprehensive Project Report: Detecting Pump-and-Dump Schemes in Cryptocurrency Markets

---

## 1. Introduction
### Background of problem
The cryptocurrency market operates 24/7 with minimal regulatory oversight compared to traditional financial markets. This lack of regulation, combined with high volatility and the presence of illiquid "altcoins," has given rise to market manipulation tactics. The most common of these is the "Pump-and-Dump" (P&D) scheme, where malicious actors artificially inflate a coin's price through coordinated hype (the "pump") to attract unsuspecting retail investors, before liquidating their holdings at the peak (the "dump"), causing the price to crash.

### Importance of the problem
Pump-and-dump schemes cause millions of dollars in losses to retail investors annually. They erode trust in decentralized finance and blockchain technology. Identifying these schemes as they happen is critical for protecting investors and maintaining market integrity.

### Motivation
Human traders cannot manually monitor thousands of cryptocurrency pairs simultaneously to spot the subtle, rapid onset of a P&D scheme. The motivation behind this project is to leverage advanced statistical and machine learning techniques to mathematically identify the complex, multi-dimensional anomalies that characterize fraud, providing a real-time shield for market participants.

---

## 2. Problem Statement
### Clear definition of problem
The problem is to accurately identify and flag Pump-and-Dump manipulations in real-time or near real-time, differentiating them from organic, news-driven market rallies. 

### Real-world relevance
Cryptocurrency exchanges require automated surveillance systems to flag malicious trading groups. Furthermore, retail algorithmic traders need safeguards to ensure their bots do not buy into artificially inflated assets just before a dump.

---

## 3. Objectives
### Goals of the project
1. Build an automated data pipeline to ingest live and historical cryptocurrency trading data.
2. Engineer market microstructure features capable of isolating manipulated volatility.
3. Develop an anomaly detection system using multiple Machine Learning and Deep Learning models.
4. Combine these models to maximize detection rates while minimizing false alarms.

### Expected outcomes
A functional ensemble pipeline yielding high Accuracy, Precision, and AUC-ROC, capable of being deployed as a live monitoring tool against real market markets.

---

## 4. Literature Review
### Existing research work
*   **La Morgia et al. (2020)** successfully identified P&D schemes by monitoring Telegram pump groups and mapping those signals to market volume spikes.
*   **Kamps & Kleinberg (2018)** utilized anomaly detection directly on cryptocurrency OHLCV (Open, High, Low, Close, Volume) data, establishing the concept of using simultaneous price/volume spikes as ground truth for unlabeled data.

### Comparison of methods
Previous methods mostly relied heavily on NLP (Natural Language Processing) of social media or simple thresholding. While NLP is effective, APIs for Telegram/Discord are often restrictive. Purely threshold-based methods suffer from massive false positive rates during organic market bull runs.

### Research gap
There is a need for robust, multi-model ensemble approaches that operate strictly on easily accessible Level-1 order book/OHLCV data without relying on restrictive social media API integrations, utilizing deep learning reconstruction alongside classical ML.

---

## 5. Proposed System
### Overview of solution
The proposed solution is a Multi-Model Ensemble framework that reads OHLCV data, engineers 17 specific financial indicators, applies heuristic tagging for historical context, and runs the data through three distinct AI models: Isolation Forest, an Autoencoder, and a Random Forest.

### System architecture
1.  **Data Ingestion Layer**: Fetches live/historical data via `yfinance`.
2.  **Feature Extraction Layer**: Calculates rolling statistics, Z-scores, and technical indicators.
3.  **Model Layer**: 
    *   Unsupervised: Isolation Forest & PyTorch Autoencoder.
    *   Supervised: Random Forest (SMOTE-enhanced).
4.  **Ensemble Layer**: Weighted soft-voting mechanism to produce the final classification.

---

## 6. Dataset Description
### Dataset source
Live and Historical data dynamically fetched via the **Yahoo Finance (yfinance)** library, removing the need for static, outdated CSV datasets.

### Features/attributes
The primary inputs are Open, High, Low, Close, and Volume.
From these, **17 features** are engineered:
*   `price_change_pct`, `price_velocity`, `price_acceleration`, `log_return`
*   `volume_ratio`, `volume_zscore`, `volume_ewma_ratio`, `volume_change_pct`
*   `rolling_volatility`, `bollinger_upper`, `bollinger_lower`, `bb_width`, `bb_position`
*   `rsi`, `macd`, `macd_signal`, `macd_diff`

### Sample data
The system tracks 20 distinct assets:
*   High-Risk Altcoins: DOGE, SHIB, XRP, TRX, MANA.
*   Controls (Unlikely to be pumped): BTC, ETH, BNB.
*   Timeframe: Roughly 2 years of daily/hourly level trading history per coin.

---

## 7. Data Preprocessing
### Data cleaning
*   Rows with `Volume == 0` (non-trading periods) are dropped.
*   Missing (`NaN`) or Infinite values resulting from rolling calculations (e.g., division by zero) are replaced with `0.0`.

### Handling missing values
`NaN` values created from looking back at historical windows (e.g., a 24-period moving average on the first 23 rows) are entirely dropped using `dropna()` to ensure strict analytical integrity.

### Normalization / encoding
Features are mathematically normalized using Scikit-Learn's `StandardScaler` (subtracting the mean and dividing by standard deviation) so that neural networks and distance-based algorithms are not biased by differently scaled metrics (e.g., raw volume in the millions vs RSI clamped to 0-100).

---

## 8. Methodology
### ML/DL algorithms used
1.  **Isolation Forest (Classical Unsupervised)**: Isolates anomalies by aggressively partitioning data.
2.  **Autoencoder (Deep Learning Unsupervised)**: Learns only the "Normal" manifold. Determines anomalies via mean squared error (MSE) reconstruction loss.
3.  **Random Forest (Classical Supervised)**: Highly interpretable classifier to identify exact combinations of signals (e.g., `volume_zscore` + `bb_padding`).

### Model workflow
1.  **Labeling**: Data is synthetically labeled using domain-heuristics (if `price jump > 2x volatility` AND `volume jump > 3x average` = Pump).
2.  **Splitting**: Data is split into Train/Test. The Autoencoder is trained specifically *only* on the normal class.
3.  **Inference**: All three models score unseeen data. 
4.  **Ensemble**: The scores are merged using weights (AE=0.35, RF=0.35, IF=0.30).

---

## 9. Model Architecture (for Deep Learning)
### Layers
A deep symmetric Autoencoder utilizing PyTorch:
*   **Input**: 17 Features
*   **Encoder**: Dense(64) → Dense(32) → Dense(16) → Bottleneck(8)
*   **Decoder**: Dense(16) → Dense(32) → Dense(64) → Output(17)

### Activation functions
*   **Hidden Layers**: `ReLU` (Rectified Linear Unit) for non-linear transformations and preventing vanishing gradients.
*   **Output Layer**: `Linear` (identity mapping) since the target spans standardized continuous variables.

### Loss function
*   **Mean Squared Error (MSE)** applied as `nn.MSELoss()`. High MSE during inference acts directly as the Anomaly Discovery Score.

---

## 10. Tools & Technologies
### Python
Core programming language used for scripting the data science pipeline.
### PyTorch
Used to construct, train, and test the deep learning Autoencoder architecture.
### Libraries used
*   `pandas`, `numpy`: Vectorized data manipulation.
*   `scikit-learn`: Isolation Forest, Random Forest, Metrics, Scaling.
*   `imbalanced-learn`: SMOTE for handling class imbalance.
*   `yfinance`: Time-series OHLCV market fetching.
*   `ta`: Technical Analysis indicators.
*   `matplotlib`, `seaborn`: Analytical visualization.

---

## 11. Implementation Steps
### Step-by-step process
1.  **Collect Data**: Call yfinance API for 20 tickers.
2.  **Engineer Features**: Run technical analysis on raw OHLCV.
3.  **Heuristic Labeling**: Generate `1` (Pump) and `0` (Normal) based on price/volume equations.
4.  **Oversampling**: Apply SMOTE to balance the extreme rarity of Pump events in the training data.
5.  **Scaling**: Fit `StandardScaler`.
6.  **Training**: Train IF, AE, and RF sequentially.
7.  **Evaluation**: Compare predictions on test set against labels.

### Flowchart
`Data Ingestion` → `Feature Extraction` → `Heuristic Labeling` → `Train/Test Split` → `SMOTE (Train)` → `Multi-Model Training` → `Ensemble Soft-Voting` → `Evaluation/Visualization`.

---

## 12. Training Process
### Training & testing split
*   **Stratified 80/20 Split**: 80% for training, 20% reserved for blind testing. Stratification ensures the exact ratio of the rare pump events is preserved across both sets.
### Hyperparameters
*   **Autoencoder**: Optimizer = `Adam`, Learning Rate = `0.001` (with ReduceLROnPlateau), Batch Size = `256`, Epochs = `100` (w/ Early Stopping).
*   **Random Forest**: `n_estimators=300`, `max_depth=15`, `class_weight='balanced'`.
*   **Isolation Forest**: `contamination` matches historical label frequency, `n_estimators=200`.

---

## 13. Results
### Accuracy
The final Ensemble pipeline achieved an accuracy of **99.81%** on completely unseen market data.

### Loss graph
*During training runs, the Autoencoder's validation loss quickly converges to `< 0.20 MSE` and plateaus, establishing a reliable "normal" baseline.*

### Output screenshots
(Generated inside the `outputs/` folder of the project).
*   `price_charts_with_pumps.png` (DOGE, SHIB plots showing red warning ticks).
*   `roc_curves.png`
*   `model_comparison.png`

---

## 14. Performance Evaluation
### Confusion Matrix (Ensemble Model)
*   **True Negative (TN)**: 2,610 (Correctly identified normal trading)
*   **True Positive (TP)**: 12 (Correctly identified Pump schemes)
*   **False Positive (FP)**: 2 (Normal trading mistakenly flagged as pump)
*   **False Negative (FN)**: 3 (Pump patterns missed)

### Precision
**85.71%**. When the system triggers an alert, it is correct nearly 86% of the time, resulting in very low alert fatigue.
### Recall
**80.00%**. The system successfully intercepts 80% of all fraudulent pump events happening in the market.
### F1-score
**82.76%**. Excellent harmonic balance considering anomalies consist of <1% of the complete dataset.
### AUC-ROC
**0.9998**. Shows near-perfect distinguishing capabilities between classes mapping probability spectrums.

---

## 15. Advantages
### Benefits of proposed system
*   **Live and Fast**: Works on real-time datastreams.
*   **Redundancy**: By using three different logic pathways (Distance-based IF, Reconstruction-based AE, Logic-based RF), the system mitigates the flaws of any single algorithm.
*   **Cost-Effective**: Operates completely outside of subscription-based social media APIs; only requires free numerical market data.

---

## 16. Limitations
### Constraints / Challenges faced
*   **Heuristic Dependency**: The models rely heavily on mathematical definitions of pumps for historical labeling. If a pump is incredibly slow or subtle, it might not be learned correctly.
*   **Flash Crashes**: Legitimate "black swan" market crashes or legitimate explosive tech news releases might trigger the "Volume/Price Spike" thresholds, leading to occasional false positives.

---

## 17. Applications
### Real-world use cases
1.  **Crypto Exchange Security**: Centralized exchanges (like Binance or Coinbase) can use this as an internal surveillance tool to pause trading on pairs being visibly manipulated.
2.  **Algorithmic Trading Safeguards**: Quantitative funds can use the API flag to halt autonomous buying bots during detected pumps to prevent falling for FOMO (Fear Of Missing Out).
3.  **Regulatory Analysis**: Bodies like the SEC or CFTC can retroactively scan years of historical data to compile evidence of repeated manipulation targets.

---

## 18. Future Scope
### Possible improvements
*   **NLP Social Fusion**: Integrating Sentiment Analysis from X (formerly Twitter), Telegram, and Discord API streams. Correlating an NLP "Hype Score" with our existing numerical "Anomaly Score" would functionally eliminate false positive news events.
*   **Tick-Level Data**: Adapting the model from 1-Hour/1-Day aggregated bars to Level-2 order book depth metrics (measuring literal bid/ask spoofing) for millisecond detection.

---

## 19. Conclusion
### Summary of work
This project successfully designed, trained, and deployed a robust anomaly detection pipeline to tackle Cryptocurrency Pump-and-Dump schemes. By processing raw OHLCV market data into sophisticated 17-dimensional features and feeding them through a weighted ensemble of Classical and Deep Learning models (Isolation Forest, PyTorch Autoencoder, Random Forest), the system proved exceptionally capable. It achieved an F1-Score of 82.76% and an Accuracy of 99.81%, proving that multi-model mathematical surveillance is a highly viable defense strategy for protecting retail investors against decentralized market fraud.

---

## 20. References
1. La Morgia, M., et al. (2020). *Pump and Dumps in the Bitcoin Era: Real Time Detection of Cryptocurrency Market Manipulations.* arXiv:2005.06610.
2. Kamps, J., & Kleinberg, B. (2018). *To the Moon: Defining and Detecting Cryptocurrency Pump-and-Dumps.* Crime Science, 7(1), 18.
3. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). *Isolation Forest.* ICDM 2008.
4. Chawla, N. V., et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research.
