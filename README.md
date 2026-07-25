# ForexLSTM — LSTM-Based Directional Prediction of EUR/USD Exchange Rates

> **Undergraduate Project (UGP)** — A deep learning framework for predicting the directional movement of EUR/USD forex exchange rates using Long Short-Term Memory (LSTM) networks with walk-forward validation.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Methodology](#methodology)
  - [Data Collection](#data-collection)
  - [Feature Engineering](#feature-engineering)
  - [Labeling Strategy](#labeling-strategy)
  - [Model Architecture](#model-architecture)
  - [Walk-Forward Validation](#walk-forward-validation)
- [Results](#results)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Setup & Usage](#setup--usage)
- [Key Learnings](#key-learnings)
- [Future Work](#future-work)
- [Author](#author)

---

## Overview

The **ForexLSTM** project investigates the effectiveness of LSTM (Long Short-Term Memory) neural networks for predicting the directional movement of the EUR/USD currency pair. The project compares LSTM performance against a Logistic Regression baseline, employing rigorous walk-forward validation to simulate realistic trading conditions and prevent data leakage.

Two experimental configurations were explored:
1. **Daily (1D) data** — ~3,600 rows spanning 2012–2025
2. **Hourly (1H) data** — ~12,300 rows spanning 2023–2025

---

## Problem Statement

Predicting foreign exchange rate movements is a challenging problem in quantitative finance. Traditional statistical methods often fall short in capturing the complex, non-linear, and temporal dependencies in financial time series data. This project explores whether deep learning — specifically LSTM networks — can outperform classical methods in predicting the short-term directional movement (Up, Down, or Neutral) of the EUR/USD exchange rate.

---

## Methodology

### Data Collection

- **Source:** Yahoo Finance via the `yfinance` Python library
- **Currency Pair:** EUR/USD (`EURUSD=X`)
- **Intervals:** Daily (1D) and Hourly (1H)
- **Columns:** Open, High, Low, Close, Volume

### Feature Engineering

A total of **10–11 technical features** are engineered from raw OHLCV data:

| Feature | Description |
|---------|-------------|
| `ret` | Log return: `log(Close_t / Close_{t-1})` |
| `ret_lag_1` to `ret_lag_30` | Lagged log returns at various horizons |
| `ema_diff` | Difference between short-term and long-term EMA (EMA crossover signal) |
| `vol_24` / `vol_30` | Rolling volatility (standard deviation of returns) |
| `rsi_14` | Relative Strength Index (14-period) |
| `atr_14` | Average True Range (14-period) |

### Labeling Strategy

A **3-class volatility-adaptive labeling** scheme is used instead of a fixed threshold:

- **Class 2 (Buy/Up):** `future_return > k × rolling_volatility`
- **Class 1 (Sell/Down):** `future_return < -k × rolling_volatility`
- **Class 0 (Hold/Neutral):** `|future_return| ≤ k × rolling_volatility`

Where `k` is a tunable sensitivity parameter (0.4–0.5) and `rolling_volatility` is computed over a 48-period window. This adaptive threshold prevents the model from overreacting to noise during low-volatility periods.

### Model Architecture

#### LSTM Model
- **Type:** Sequential (Keras/TensorFlow)
- **Layers:**
  - LSTM layer (64 units) with Dropout
  - Dense layer with softmax activation (3 classes)
- **Loss:** Categorical Cross-Entropy
- **Optimizer:** Adam with learning rate scheduling
- **Callbacks:** EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- **Class Weighting:** Used to handle class imbalance

#### Baseline — Logistic Regression
- **Solver:** L-BFGS
- **Class Weighting:** Balanced
- **Max Iterations:** 2000

### Walk-Forward Validation

Unlike traditional train/test splits, this project employs **walk-forward (rolling window) validation** — the gold standard for financial time series:

```
Window 1: [Train: months 1-3] → [Validate: month 4]
Window 2: [Train: months 2-4] → [Validate: month 5]
Window 3: [Train: months 3-5] → [Validate: month 6]
...
```

**Key principles:**
- ✅ Scaler is always fit on training data only (no data leakage)
- ✅ Model is retrained fresh for each fold
- ✅ Validation data is strictly future data
- ✅ Multiple folds provide robust performance estimates

---

## Results

### Experiment 1: Daily Data (2012–2025)

| Metric | Logistic Regression | LSTM |
|--------|:-------------------:|:----:|
| **Raw Accuracy** | 32.9% | 35.3% |
| **Macro F1** | 30.0% | 33.7% |
| **Directional Accuracy** | — | **45.8%** |
| **MCC Score** | — | 0.20 |

### Experiment 2: Hourly Data (2023–2025)

| Metric | Logistic Regression | LSTM |
|--------|:-------------------:|:----:|
| **Raw Accuracy** | 37.3% | 39.0% |
| **Macro F1** | 33.9% | 38.1% |
| **Directional Accuracy** | — | **51.3%** |
| **MCC Score** | — | 0.27 |

> **Key Finding:** The LSTM model consistently outperforms the Logistic Regression baseline across both time granularities. The hourly model achieves 51.3% directional accuracy — above the 50% random baseline for a 3-class problem — indicating the model captures meaningful temporal patterns.

---

## Project Structure

```
ForexLSTM/
├── README.md                              # This file
├── Project_Report.md                      # Detailed project report
├── Interview_Preparation.md               # Interview prep guide
├── Final_LSTM_project.ipynb               # Daily (1D) data experiment
├── Improved_LSTM_Notebook.ipynb           # Hourly (1H) data experiment
├── LSTM_project.ipynb                     # Initial/exploratory notebook
├── LSTM_tuned_model.ipynb                 # Hyperparameter tuning notebook
├── UG.ipynb / UG2.ipynb / new.ipynb       # Early experimental notebooks
├── lstm_forex_model.keras                 # Saved trained LSTM model
├── eurusd_hourly_lstm_dataset.csv         # Hourly dataset
├── eurusd_lstm_dataset.csv                # Daily dataset
├── improved_LSTM_1day_data_set.csv        # Cleaned daily dataset
├── improved_LSTM_data_set.csv             # Cleaned hourly dataset
├── new_improved_LSTM_data_set.csv         # Latest cleaned hourly dataset
└── correlation_heatmap.png                # Feature correlation visualization
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| **Language** | Python 3.x |
| **Deep Learning** | TensorFlow / Keras |
| **Data Handling** | Pandas, NumPy |
| **ML Baseline** | Scikit-learn (LogisticRegression, StandardScaler) |
| **Data Source** | Yahoo Finance (`yfinance`) |
| **Visualization** | Matplotlib, Seaborn |
| **Evaluation** | Accuracy, F1-score, MCC, Confusion Matrix, Classification Report |

---

## Setup & Usage

### Prerequisites

```bash
pip install tensorflow numpy pandas yfinance matplotlib scikit-learn seaborn
```

### Running the Experiments

1. **Daily Data Experiment:**
   Open `Final_LSTM_project.ipynb` in Jupyter Notebook and run all cells top-to-bottom.

2. **Hourly Data Experiment:**
   Open `Improved_LSTM_Notebook.ipynb` in Jupyter Notebook and run all cells top-to-bottom.

> **Note:** The notebooks will automatically download fresh data from Yahoo Finance. Ensure you have an active internet connection.

---

## Key Learnings

1. **Walk-forward validation is essential** for financial time series — standard k-fold cross-validation causes data leakage.
2. **Volatility-adaptive labeling** provides more meaningful class boundaries than fixed thresholds.
3. **LSTM networks can capture temporal dependencies** in forex data that simpler models miss.
4. **Hourly data provides better signal** than daily data for short-term directional prediction.
5. **Class imbalance handling** (via class weights) significantly impacts model performance.
6. **Learning rate scheduling** (ReduceLROnPlateau) is crucial for stable LSTM training.

---

## Future Work

- Explore **Transformer-based architectures** (e.g., Temporal Fusion Transformer) for improved attention over long sequences
- Incorporate **fundamental data** (interest rates, economic indicators) alongside technical features
- Implement a **full backtesting framework** with position sizing and transaction costs
- Investigate **multi-currency models** for transfer learning across forex pairs
- Deploy the model as a **real-time prediction API**

---

## Author

**Manjit** — Undergraduate Project (UGP)

---

*This project was developed as part of an undergraduate research initiative to explore the application of deep learning in quantitative finance.*
