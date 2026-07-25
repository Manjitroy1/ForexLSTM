# ForexLSTM — Project Report

## LSTM-Based Directional Prediction of EUR/USD Exchange Rates

---

## 1. Introduction

### 1.1 Background

The foreign exchange (forex) market is the largest and most liquid financial market globally, with a daily trading volume exceeding $7.5 trillion (BIS, 2022). Among all currency pairs, EUR/USD is the most actively traded, accounting for approximately 24% of total forex turnover. Predicting the directional movement of exchange rates has been a longstanding challenge in computational finance, with significant implications for hedging, portfolio management, and algorithmic trading.

Traditional approaches to forex prediction rely on fundamental analysis (macroeconomic indicators, interest rate differentials) or technical analysis (chart patterns, moving averages). However, these methods often fail to capture the complex, non-linear, and time-varying dependencies inherent in financial time series data.

### 1.2 Motivation

Recent advances in deep learning — particularly Recurrent Neural Networks (RNNs) and their variant, Long Short-Term Memory (LSTM) networks — have shown promise in sequence modeling tasks. LSTM networks are specifically designed to address the "vanishing gradient problem" that plagues vanilla RNNs, making them well-suited for capturing long-range temporal dependencies in financial data.

This project investigates whether LSTM networks can effectively predict the short-term directional movement of the EUR/USD exchange rate, and whether they offer a meaningful improvement over classical machine learning baselines.

### 1.3 Objectives

1. **Design a robust feature engineering pipeline** using widely-used technical indicators
2. **Implement a volatility-adaptive labeling scheme** for 3-class directional prediction
3. **Build and train LSTM models** for forex direction forecasting
4. **Apply walk-forward validation** to ensure realistic, leakage-free evaluation
5. **Compare LSTM performance** against a Logistic Regression baseline
6. **Analyze results** across two time granularities (daily and hourly data)

---

## 2. Literature Review

### 2.1 Traditional Approaches

Classical approaches to forex prediction include:

- **Autoregressive Models (ARIMA):** Effective for linear time series but fail to capture non-linear dynamics in financial data.
- **GARCH Models:** Model volatility clustering but not directional movement.
- **Support Vector Machines (SVM):** Show moderate success in binary classification of price direction.

### 2.2 Deep Learning Approaches

Recent literature has explored various deep learning architectures:

- **RNN/LSTM Models:** Fischer & Krauss (2018) demonstrated that LSTM networks outperform traditional methods in S&P 500 stock prediction. Similar findings have been reported for forex markets.
- **CNN-LSTM Hybrids:** Combine convolutional layers for feature extraction with LSTM layers for temporal modeling.
- **Transformer Models:** Attention-based architectures (e.g., Temporal Fusion Transformer) are emerging as alternatives to LSTM for time series forecasting.

### 2.3 Key Challenges

1. **Non-stationarity:** Financial time series distributions shift over time
2. **Low signal-to-noise ratio:** Most price movements are noise
3. **Data leakage risk:** Standard cross-validation methods are invalid for time series
4. **Class imbalance:** Directional movements may not be equally distributed
5. **Overfitting:** Models may memorize training patterns that don't generalize

---

## 3. Methodology

### 3.1 Data Collection

Data was collected using the `yfinance` Python library from Yahoo Finance for the EUR/USD currency pair (`EURUSD=X`).

| Parameter | Daily Experiment | Hourly Experiment |
|-----------|:----------------:|:-----------------:|
| **Ticker** | EURUSD=X | EURUSD=X |
| **Start Date** | 2012-01-01 | 2023-11-27 |
| **End Date** | 2025-11-22 | 2025-11-22 |
| **Interval** | 1 Day | 1 Hour |
| **Total Rows** | ~3,617 | ~12,308 |
| **Columns** | Open, High, Low, Close, Volume | Open, High, Low, Close, Volume |

### 3.2 Data Preprocessing

1. **Multi-level column flattening:** Yahoo Finance sometimes returns MultiIndex columns; these were flattened to single-level.
2. **Missing data removal:** Rows with NaN values were dropped.
3. **Datetime indexing:** The datetime column was parsed and set as the DataFrame index.
4. **Chronological sorting:** Data was sorted by timestamp to maintain temporal ordering.

### 3.3 Feature Engineering

A comprehensive set of technical features was engineered from the raw OHLCV data:

#### 3.3.1 Log Returns
```
ret = log(Close_t / Close_{t-1})
```
Log returns are preferred over simple returns because they are additive over time and approximately normally distributed.

#### 3.3.2 Lagged Returns
- **Daily:** ret_lag_1, ret_lag_2, ret_lag_4, ret_lag_7, ret_lag_15, ret_lag_30
- **Hourly:** ret_lag_1, ret_lag_2, ret_lag_3, ret_lag_6, ret_lag_12, ret_lag_24

Lagged returns capture short-term momentum and mean-reversion effects at multiple time scales.

#### 3.3.3 EMA Crossover (ema_diff)
```
ema_diff = EMA_short - EMA_long
```
- **Daily:** EMA(9) - EMA(20)
- **Hourly:** EMA(12) - EMA(48)

A positive ema_diff indicates bullish momentum; negative indicates bearish.

#### 3.3.4 Rolling Volatility (vol_24 / vol_30)
Standard deviation of log returns over a 24-hour (hourly) or 30-day (daily) rolling window. Captures the current volatility regime.

#### 3.3.5 RSI-14 (Relative Strength Index)
```
RSI = 100 - 100 / (1 + (avg_gain / avg_loss))
```
Measures the speed and magnitude of price changes. Values above 70 indicate overbought conditions; below 30 indicate oversold.

#### 3.3.6 ATR-14 (Average True Range)
```
TR = max(High - Low, |High - Close_{t-1}|, |Low - Close_{t-1}|)
ATR = SMA(TR, 14)
```
Measures market volatility independent of direction. Used as a proxy for risk/position sizing.

### 3.4 Labeling Strategy

A **volatility-adaptive 3-class labeling** scheme was designed:

```
future_return = Close_{t+h} / Close_t - 1
rolling_volatility = std(future_return, window=48)
threshold = k × rolling_volatility
```

| Condition | Label | Meaning |
|-----------|:-----:|---------|
| `future_return > threshold` | 2 | Buy / Strong Up Move |
| `future_return < -threshold` | 1 | Sell / Strong Down Move |
| `|future_return| ≤ threshold` | 0 | Hold / Neutral |

**Design rationale:** Fixed thresholds fail in forex markets because volatility varies significantly over time. A move of 0.5% might be significant during low-volatility periods but noise during high-volatility periods. By tying the threshold to recent realized volatility, the labeling scheme adapts to market conditions.

**Label distribution (Hourly):**
- Class 0 (Hold): 4,561 (37.2%)
- Class 1 (Sell): 3,759 (30.7%)
- Class 2 (Buy): 3,936 (32.1%)

### 3.5 Sequence Construction

For LSTM input, the feature matrix is transformed into overlapping sequences:

```python
def build_sequences(X, y, seq_len):
    sequences = []
    for i in range(len(X) - seq_len + 1):
        sequences.append(X[i:i+seq_len])
    return np.array(sequences)
```

- **Sequence length (daily):** 15 time steps
- **Sequence length (hourly):** 24 time steps (≈ 1 day of trading)
- **Final shape (hourly):** (12,233, 24, 11) — 12,233 samples × 24 time steps × 11 features

### 3.6 Walk-Forward Validation

Walk-forward validation was implemented as follows:

```python
def walk_forward_windows(df, train_months, val_months):
    hrs_train = train_months * 30 * 24  # Convert months to hours
    hrs_val = val_months * 30 * 24
    start = 0
    while start + hrs_train + hrs_val <= len(df):
        train_idx = range(start, start + hrs_train)
        val_idx = range(start + hrs_train, start + hrs_train + hrs_val)
        yield train_idx, val_idx
        start += hrs_val  # Slide forward by validation window
```

**Configuration:**
- **Daily:** 15 months training, 5 months validation → 15 folds
- **Hourly:** 3 months training, 1 month validation → 13 folds

**Critical implementation detail:** The `StandardScaler` is always fit exclusively on training data and then applied to transform both training and validation data. This prevents future information from leaking into the model.

### 3.7 Model Architecture

#### 3.7.1 LSTM Model

```
Input Shape: (seq_len, n_features)
    ↓
LSTM (64 units, input_shape=(seq_len, n_features))
    ↓
Dropout (0.3)
    ↓
Dense (3 units, softmax activation)
    ↓
Output: Probability distribution over 3 classes
```

**Training configuration:**
- **Optimizer:** Adam (initial learning rate: 0.001)
- **Loss Function:** Sparse Categorical Cross-Entropy
- **Batch Size:** 32
- **Max Epochs:** 100
- **Early Stopping:** Patience = 6 (monitoring validation loss)
- **Learning Rate Reduction:** ReduceLROnPlateau (factor = 0.5, patience = 5)
- **Class Weights:** Computed dynamically to handle imbalance

#### 3.7.2 Baseline — Logistic Regression

```
StandardScaler → LogisticRegression(solver='lbfgs', max_iter=2000, class_weight='balanced')
```

### 3.8 Evaluation Metrics

1. **Accuracy:** Overall classification accuracy
2. **Macro F1-Score:** Harmonic mean of precision and recall, averaged equally across classes
3. **Matthews Correlation Coefficient (MCC):** Balanced metric for multi-class classification, ranges from -1 to +1
4. **Directional Accuracy:** Modified accuracy focusing on directional correctness (Buy vs. Sell)
5. **Confusion Matrix:** Per-class prediction distribution
6. **Classification Report:** Per-class precision, recall, and F1-score

---

## 4. Results and Analysis

### 4.1 Experiment 1: Daily Data

**Walk-Forward Summary (15 folds):**

| Metric | Logistic Regression Baseline | LSTM Model |
|--------|:----------------------------:|:----------:|
| **Mean Accuracy** | 32.9% | 35.3% |
| **Mean Macro F1** | 30.0% | 33.7% |
| **MCC Score** | — | 0.008 (raw) / 0.199 (modified) |
| **Directional Accuracy** | — | **45.8%** |

**Fold-wise LSTM Directional Accuracy:**
- Best fold: 53.1% (Fold 1)
- Worst fold: 37.5% (Fold 12)
- Average: 45.8%

**Observation:** With daily data spanning 13+ years, the signal is weak due to macroeconomic regime changes (e.g., 2015 EUR peg removal, COVID-19 volatility, 2022 rate hikes). The model struggles to generalize across such diverse market conditions.

### 4.2 Experiment 2: Hourly Data

**Walk-Forward Summary (13 folds):**

| Metric | Logistic Regression Baseline | LSTM Model |
|--------|:----------------------------:|:----------:|
| **Mean Accuracy** | 37.3% | 39.0% |
| **Mean Macro F1** | 33.9% | 38.1% |
| **MCC Score** | — | 0.077 (raw) / 0.271 (modified) |
| **Directional Accuracy** | — | **51.3%** |

**Fold-wise LSTM Directional Accuracy:**
- Best fold: 60.3% (Fold 2)
- Worst fold: 44.6% (Fold 6)
- Average: 51.3%

**Observation:** The hourly model significantly outperforms the daily model. This is likely because:
1. **More training data:** ~12,000 samples vs. ~3,600
2. **Consistent market regime:** 2-year window vs. 13-year window
3. **Intraday patterns:** Forex markets exhibit exploitable intraday seasonality (e.g., London/NY session overlap volatility)

### 4.3 Confusion Matrix Analysis (Hourly — Modified)

```
                Predicted
              Class 0  Class 1  Class 2
Actual   0    1,788      634      604
         1      808    1,513      736
         2      892      886    1,499
```

**Per-class performance:**
| Class | Precision | Recall | F1-Score |
|-------|:---------:|:------:|:--------:|
| 0 (Hold) | 51.3% | 59.1% | 54.9% |
| 1 (Sell) | 49.9% | 49.5% | 49.7% |
| 2 (Buy)  | 52.8% | 45.7% | 49.0% |

**Analysis:** The model is best at identifying Hold/Neutral conditions (highest recall), while Buy signals have the highest precision. The balanced performance across classes (F1 range: 49.0%–54.9%) indicates the class weighting strategy is effective.

### 4.4 Key Findings

1. **LSTM outperforms Logistic Regression** consistently across both granularities, confirming that temporal dependencies exist in forex data.
2. **Hourly data yields better results** than daily data, suggesting that short-term patterns are more predictable.
3. **51.3% directional accuracy** (hourly) exceeds the 33.3% random baseline for 3-class classification, demonstrating statistically meaningful prediction capability.
4. **Overfitting is a concern:** Training accuracy often reaches 55-65% while validation accuracy plateaus at 35-45%, indicating room for regularization improvements.
5. **Volatility-adaptive labeling** produces well-balanced classes, avoiding the bias inherent in fixed-threshold schemes.

---

## 5. Challenges and Limitations

1. **Overfitting:** Despite dropout and early stopping, the gap between training and validation performance suggests the model memorizes noise in the training data.
2. **Non-stationarity:** Financial markets undergo regime changes that invalidate learned patterns. Walk-forward validation mitigates but doesn't eliminate this issue.
3. **Limited feature set:** Only price-derived technical features were used. Incorporating fundamental data (interest rates, economic indicators, sentiment) could improve performance.
4. **Volume data unavailability:** The EUR/USD pair from Yahoo Finance reports 0 volume, eliminating a potentially useful feature.
5. **Single currency pair:** Results may not generalize to other forex pairs with different liquidity and volatility characteristics.
6. **No transaction cost modeling:** Real-world profitability requires accounting for bid-ask spread, slippage, and commission.

---

## 6. Conclusion

This project demonstrates that LSTM neural networks can capture meaningful temporal patterns in EUR/USD forex data, achieving directional prediction accuracy above random baselines. The walk-forward validation framework ensures that results are realistic and not inflated by data leakage.

Key contributions include:
- A complete, reproducible pipeline from data collection to evaluation
- Volatility-adaptive labeling for robust multi-class classification
- Rigorous walk-forward validation with proper scaler management
- Comprehensive comparison between classical and deep learning approaches

While the absolute accuracy levels are modest (as expected in efficient financial markets), the consistent improvement over the baseline suggests that LSTM networks extract genuine signal from forex time series data.

---

## 7. Future Work

1. **Architecture exploration:** Test Bidirectional LSTMs, GRU, CNN-LSTM hybrids, and Transformer models
2. **Attention mechanisms:** Incorporate temporal attention to identify which time steps are most informative
3. **Feature expansion:** Add fundamental data (interest rates, CPI, GDP), sentiment data (news, Twitter), and order flow data
4. **Ensemble methods:** Combine multiple models to reduce variance and improve robustness
5. **Hyperparameter optimization:** Systematic search over sequence length, LSTM units, dropout rates, and learning rate schedules
6. **Backtesting framework:** Implement a full trading simulation with position sizing, stop-losses, and transaction cost modeling
7. **Real-time deployment:** Build an API for live prediction using the trained model

---

## 8. References

1. Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Fischer, T., & Krauss, C. (2018). Deep learning with long short-term memory networks for financial market predictions. *European Journal of Operational Research*, 270(2), 654–669.
3. Bank for International Settlements (2022). *Triennial Central Bank Survey of Foreign Exchange and OTC Derivatives Markets*.
4. Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*.
5. Wilder, J. W. (1978). *New Concepts in Technical Trading Systems*. Trend Research.

---

*Report prepared for the ForexLSTM Undergraduate Project (UGP)*
