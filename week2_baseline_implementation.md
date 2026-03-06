# Week 2: Baseline Implementation

## Overview
Implement a traditional LSTM model as the baseline for comparison. This establishes the benchmark that LLM approaches must beat.

---

## Task 4: Implement LSTM Model for Price Direction Prediction

### Objective
Build a simple LSTM that predicts 24-hour price direction (up/down) using historical price data.

### Model Specifications

**Input Features**
- Last 168 hours (7 days) of OHLCV data
- Simple feature engineering:
  - Returns: (close - close_prev) / close_prev
  - Log returns: log(close / close_prev)
  - Moving averages: 24h, 72h
  - Volume change

**Target Variable**
- Binary: 1 if price increases in next 24h, 0 if decreases
- Calculate: `sign(close[t+24] - close[t])`

**Architecture**
```python
# Simple LSTM architecture
LSTM(64 units) 
→ Dropout(0.2)
→ LSTM(32 units)
→ Dropout(0.2)
→ Dense(16, activation='relu')
→ Dense(1, activation='sigmoid')
```

### Implementation Requirements

```python
import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import StandardScaler

# Key functions to implement:
# 1. prepare_features(df) - create features from OHLCV
# 2. create_sequences(data, lookback=168) - sliding windows
# 3. build_lstm_model() - model architecture
# 4. train_model(X_train, y_train) - training loop
# 5. evaluate_model(X_test, y_test) - metrics
```

### Deliverable
- File: `baseline_lstm.py`
- Contains: data preprocessing, model definition, training, evaluation
- Should be runnable as: `python baseline_lstm.py`

### Validation Checklist
- [ ] Model trains without errors
- [ ] Uses proper train/validation/test split (chronological)
- [ ] Achieves >50% accuracy (better than random)
- [ ] Code is documented with comments

---

## Task 5: Train and Test on Historical Data

### Objective
Train the LSTM on 2017-2023 data and evaluate on 2024 data.

### Data Split Strategy

**Training Set**: 2017-01-01 to 2021-12-31 (5 years)
- Used for model learning
- ~43,800 hours of data

**Validation Set**: 2022-01-01 to 2022-12-31 (1 year)
- Used for hyperparameter tuning
- ~8,760 hours of data

**Test Set**: 2023-01-01 to 2024-12-31 (2 years)
- Used for final evaluation
- ~17,520 hours of data
- This is your benchmark performance

### Training Configuration

```python
# Hyperparameters
lookback_hours = 168  # 7 days
batch_size = 64
epochs = 50
learning_rate = 0.001
early_stopping_patience = 10

# Save best model based on validation accuracy
```

### Important Notes
- **No data leakage**: Test data must not influence training
- **No future data**: Features at time t cannot use data from t+1
- **Chronological order**: Maintain temporal ordering in splits
- **Standardization**: Fit scaler only on training data

### Deliverable
- File: `trained_lstm_model.h5` (saved Keras model)
- File: `scaler.pkl` (fitted StandardScaler)
- Training script that saves these artifacts

### Validation Checklist
- [ ] Training completes successfully
- [ ] Model converges (loss decreases)
- [ ] Validation accuracy tracked during training
- [ ] Best model saved to disk

---

## Task 6: Record Baseline Performance

### Objective
Evaluate the trained LSTM on 2024 test data and document comprehensive metrics.

### Metrics to Calculate

**Classification Metrics**
```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Calculate all metrics on test set predictions
```

**Trading Simulation Metrics**
```python
# Simulate simple trading strategy:
# - Buy when model predicts UP
# - Hold when model predicts DOWN
# 
# Calculate:
# - Total return
# - Sharpe ratio
# - Max drawdown
# - Win rate
```

**Temporal Performance**
```python
# Break down accuracy by:
# - Month (is model better in some months?)
# - Regime (which regimes is model good/bad at?)
# - Volatility level (high vs low vol periods)
```

### Deliverable Format

Create a results file: `baseline_results.json`

```json
{
  "model": "LSTM Baseline",
  "test_period": "2023-01-01 to 2024-12-31",
  "metrics": {
    "accuracy": 0.XX,
    "precision": 0.XX,
    "recall": 0.XX,
    "f1_score": 0.XX
  },
  "trading_simulation": {
    "total_return": 0.XX,
    "sharpe_ratio": 0.XX,
    "max_drawdown": 0.XX,
    "win_rate": 0.XX
  },
  "confusion_matrix": [[TP, FP], [FN, TN]],
  "notes": "Any observations about model behavior"
}
```

### Analysis Script

Create: `evaluate_baseline.py`

```python
# Load test data
# Load trained model
# Make predictions
# Calculate all metrics
# Save results to JSON
# Generate visualization plots
```

### Visualizations to Create

1. **Predictions vs Actual**: Time series plot showing predicted vs actual direction
2. **Confusion Matrix**: Heatmap of predictions
3. **Equity Curve**: Cumulative returns from trading simulation
4. **Accuracy by Regime**: Bar chart of accuracy per regime

Save plots to: `results/baseline_plots/`

### Deliverable
- File: `evaluate_baseline.py`
- File: `baseline_results.json`
- Folder: `results/baseline_plots/` with 4 visualizations

### Validation Checklist
- [ ] All metrics calculated correctly
- [ ] Results saved in structured format
- [ ] Visualizations are clear and labeled
- [ ] Can reproduce results by re-running script

---

## End of Week 2 Deliverables

You should have:
1. `baseline_lstm.py` - Model implementation
2. `trained_lstm_model.h5` - Saved model
3. `scaler.pkl` - Fitted preprocessor
4. `evaluate_baseline.py` - Evaluation script
5. `baseline_results.json` - Performance metrics
6. `results/baseline_plots/` - Visualizations

**Critical Output**: The accuracy score from `baseline_results.json` is your benchmark. All subsequent LLM approaches must be compared against this number.

---

## Notes for Claude Code

- Use TensorFlow/Keras for LSTM (most common)
- Set random seeds for reproducibility
- Use GPU if available but ensure CPU fallback
- Monitor training with tensorboard if time permits
- Save checkpoints during training
- Document any training issues or anomalies
