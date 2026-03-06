# Week 3: LLM Without Memory

## Overview
Test LLM (GPT-4 or Claude) for price prediction using only recent data, no historical regime context. This establishes whether LLMs can do the task at all before adding memory.

---

## Task 7: Create Prompt for LLM Price Prediction

### Objective
Design a prompt that gives the LLM recent Bitcoin data and asks for 24h direction prediction.

### Prompt Template

```python
PROMPT_TEMPLATE = """You are a Bitcoin price analyst. Based on the data below, predict whether Bitcoin price will go UP or DOWN in the next 24 hours.

Recent 7-day Bitcoin data:
{price_data}

Recent news (if any):
{news_events}

Provide your prediction in this exact format:
PREDICTION: [UP/DOWN]
CONFIDENCE: [0-100]
REASONING: [Brief 2-3 sentence explanation]

Focus on:
- Price momentum and trends
- Volume patterns
- Any significant events
- Technical levels

Keep reasoning concise and actionable.
"""
```

### Data Formatting Function

```python
def format_price_data(df_7days):
    """
    Convert 7 days of OHLCV data into LLM-readable format
    
    Options:
    1. Summary statistics (preferred for token efficiency)
    2. Daily OHLC table
    3. Hourly data (token-heavy, use sparingly)
    
    Example output:
    "Last 7 days summary:
    - Start price: $45,230
    - End price: $46,890
    - High: $47,200
    - Low: $44,800
    - 7-day return: +3.67%
    - Volatility: 2.1%
    - Volume trend: Increasing (+15%)
    - Price trend: Upward with consolidation"
    """
    pass

def format_news_events(news_df, date):
    """
    Get news from last 7 days before the prediction date
    
    Example output:
    "Recent events:
    - Jan 15: SEC approves spot Bitcoin ETFs
    - Jan 12: Grayscale reports $200M inflows"
    """
    pass
```

### Deliverable
- File: `llm_prompts.py`
- Contains: PROMPT_TEMPLATE, formatting functions, API call wrapper

### Validation Checklist
- [ ] Prompt is clear and unambiguous
- [ ] Output format is structured (UP/DOWN/CONFIDENCE/REASONING)
- [ ] Token count is reasonable (<1000 tokens per prediction)
- [ ] Formatting functions handle edge cases

---

## Task 8: Test LLM on 2024 Data

### Objective
Run the LLM prediction on the same 2024 test set used for LSTM baseline.

### Implementation Requirements

```python
import openai  # or anthropic
import pandas as pd
from tqdm import tqdm
import time

def predict_with_llm(date, price_data, news_data, model="gpt-4"):
    """
    Make a single prediction for given date
    
    Args:
        date: prediction date
        price_data: 7 days of OHLCV before date
        news_data: news events in last 7 days
        model: LLM model to use
    
    Returns:
        {
            'date': date,
            'prediction': 'UP' or 'DOWN',
            'confidence': 0-100,
            'reasoning': str,
            'actual': 'UP' or 'DOWN',
            'correct': bool
        }
    """
    # Format data
    formatted_price = format_price_data(price_data)
    formatted_news = format_news_events(news_data, date)
    
    # Create prompt
    prompt = PROMPT_TEMPLATE.format(
        price_data=formatted_price,
        news_events=formatted_news
    )
    
    # Call LLM API
    response = call_llm_api(prompt, model)
    
    # Parse response
    prediction = parse_llm_response(response)
    
    # Get actual outcome
    actual = get_actual_direction(date)
    
    return {
        'date': date,
        'prediction': prediction['direction'],
        'confidence': prediction['confidence'],
        'reasoning': prediction['reasoning'],
        'actual': actual,
        'correct': prediction['direction'] == actual
    }

def run_llm_evaluation(test_dates, model="gpt-4"):
    """
    Run LLM predictions for all test dates
    
    Note: Add rate limiting and error handling
    """
    results = []
    
    for date in tqdm(test_dates):
        try:
            result = predict_with_llm(date, ...)
            results.append(result)
            time.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"Error on {date}: {e}")
            continue
    
    return pd.DataFrame(results)
```

### Testing Strategy

**Sample Testing (Recommended)**
- Don't test every hour (too expensive)
- Sample 1 prediction per day = ~365 predictions for 2024
- Or sample 1 prediction per week = ~52 predictions
- Ensure samples are evenly distributed across regimes

**Cost Estimation**
```python
# Rough costs (as of 2024):
# GPT-4: ~$0.03 per 1K input tokens, ~$0.06 per 1K output tokens
# Claude: ~$0.015 per 1K input tokens, ~$0.075 per 1K output tokens

# Estimated per prediction:
# Input: ~800 tokens
# Output: ~200 tokens
# Cost per prediction: ~$0.03-0.04

# For 365 daily predictions: ~$12-15
# For 52 weekly predictions: ~$2-3
```

### Error Handling

```python
# Handle common issues:
# - API timeouts
# - Rate limits
# - Parsing errors (LLM doesn't follow format)
# - Invalid predictions (neither UP nor DOWN)

# Save progress incrementally
# Allow resuming from last saved prediction
```

### Deliverable
- File: `llm_no_memory.py`
- Contains: prediction loop, API calls, error handling
- Saves results incrementally to: `results/llm_no_memory_predictions.csv`

### Validation Checklist
- [ ] Script handles API errors gracefully
- [ ] Results saved incrementally (can resume if interrupted)
- [ ] All predictions parsed successfully
- [ ] Dates align with baseline test set

---

## Task 9: Calculate and Record LLM Performance

### Objective
Evaluate LLM predictions using same metrics as baseline, enabling direct comparison.

### Metrics Calculation

```python
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def calculate_llm_metrics(predictions_df):
    """
    Calculate same metrics as baseline for fair comparison
    """
    # Convert UP/DOWN to 1/0
    y_pred = (predictions_df['prediction'] == 'UP').astype(int)
    y_true = (predictions_df['actual'] == 'UP').astype(int)
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred)
    }
    
    # Add LLM-specific metrics
    metrics['avg_confidence'] = predictions_df['confidence'].mean()
    metrics['confidence_calibration'] = calculate_calibration(predictions_df)
    
    return metrics

def calculate_calibration(predictions_df):
    """
    Check if confidence scores match actual accuracy
    Example: 
    - When LLM says 80% confidence, is it right 80% of time?
    """
    bins = [0, 50, 60, 70, 80, 90, 100]
    calibration = {}
    
    for i in range(len(bins)-1):
        mask = (predictions_df['confidence'] >= bins[i]) & \
               (predictions_df['confidence'] < bins[i+1])
        subset = predictions_df[mask]
        if len(subset) > 0:
            actual_accuracy = subset['correct'].mean()
            calibration[f"{bins[i]}-{bins[i+1]}%"] = {
                'count': len(subset),
                'accuracy': actual_accuracy
            }
    
    return calibration
```

### Analysis by Regime

```python
def analyze_by_regime(predictions_df, regimes_df):
    """
    Break down LLM performance by Bitcoin regime
    """
    # Merge predictions with regime labels
    # Calculate accuracy for each regime
    # Identify which regimes LLM struggles with
    pass
```

### Comparative Analysis

```python
def compare_to_baseline(llm_results, baseline_results):
    """
    Direct comparison with LSTM baseline
    """
    comparison = {
        'llm_accuracy': llm_results['accuracy'],
        'baseline_accuracy': baseline_results['accuracy'],
        'improvement': llm_results['accuracy'] - baseline_results['accuracy'],
        'llm_better': llm_results['accuracy'] > baseline_results['accuracy']
    }
    
    # Statistical significance test (McNemar's test)
    # Only valid if predictions are on same dates
    
    return comparison
```

### Deliverable Format

Create: `llm_no_memory_results.json`

```json
{
  "model": "GPT-4 (No Memory)",
  "test_period": "2024-01-01 to 2024-12-31",
  "num_predictions": 365,
  "metrics": {
    "accuracy": 0.XX,
    "precision": 0.XX,
    "recall": 0.XX,
    "f1_score": 0.XX,
    "avg_confidence": 0.XX
  },
  "calibration": {
    "50-60%": {"count": 45, "accuracy": 0.53},
    "60-70%": {"count": 89, "accuracy": 0.64},
    "...": "..."
  },
  "by_regime": {
    "Regime 6": {"accuracy": 0.XX, "count": 120},
    "Regime 7": {"accuracy": 0.XX, "count": 245}
  },
  "comparison_to_baseline": {
    "baseline_accuracy": 0.XX,
    "llm_accuracy": 0.XX,
    "improvement": +0.XX or -0.XX,
    "llm_better": true or false
  },
  "cost": {
    "total_api_calls": 365,
    "estimated_cost_usd": 13.50
  }
}
```

### Visualizations

Create these plots in `results/llm_no_memory_plots/`:

1. **Accuracy Comparison**: Bar chart (LSTM vs LLM)
2. **Confidence Calibration**: Expected vs actual accuracy by confidence bin
3. **Predictions Timeline**: Time series of correct/incorrect predictions
4. **Regime Performance**: Accuracy by regime (both models)

### Deliverable
- File: `evaluate_llm_no_memory.py`
- File: `llm_no_memory_results.json`
- Folder: `results/llm_no_memory_plots/`

### Validation Checklist
- [ ] All metrics calculated correctly
- [ ] Direct comparison to baseline is fair (same test set)
- [ ] Calibration analysis shows if LLM is over/under-confident
- [ ] Regime analysis identifies weak points
- [ ] Results clearly show if LLM helps without memory

---

## End of Week 3 Deliverables

You should have:
1. `llm_prompts.py` - Prompt templates and formatting
2. `llm_no_memory.py` - Prediction implementation
3. `results/llm_no_memory_predictions.csv` - Raw predictions
4. `evaluate_llm_no_memory.py` - Evaluation script
5. `llm_no_memory_results.json` - Performance metrics
6. `results/llm_no_memory_plots/` - Visualizations

**Key Question Answered**: Can LLMs predict Bitcoin price direction without any historical regime knowledge? How does it compare to LSTM?

---

## Notes for Claude Code

- Use async API calls if possible to speed up testing
- Cache API responses to avoid re-calling on script re-runs
- Set random seed for sampling if not testing all dates
- Monitor API costs in real-time
- Save reasoning text - it will be useful for qualitative analysis
- Handle cases where LLM refuses to predict or gives unclear answer
