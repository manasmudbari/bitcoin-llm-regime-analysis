# Week 4: LLM With Adaptive Memory

## Overview
Implement the core innovation: give the LLM historical regime memory and test if it improves predictions. This is the breakthrough concept - adaptive concept drift memory.

---

## Task 10: Create Regime-Aware Prompt

### Objective
Design a prompt that includes current regime information and historical regime context.

### Enhanced Prompt Template

```python
PROMPT_WITH_MEMORY = """You are a Bitcoin price analyst with knowledge of historical market regimes.

CURRENT REGIME: {current_regime_name}
Started: {regime_start_date}
Duration: {regime_duration} days
Characteristics: {regime_description}

HISTORICAL REGIME CONTEXT:
{regime_history}

RECENT 7-DAY DATA:
{price_data}

RECENT NEWS:
{news_events}

Based on your understanding of the current regime and how similar regimes behaved historically, predict whether Bitcoin price will go UP or DOWN in the next 24 hours.

Consider:
1. Is the current regime stable or showing signs of transition?
2. How did price move in similar market conditions historically?
3. Are there early warning signs of regime change?
4. What patterns are typical for this regime?

Provide your prediction in this exact format:
PREDICTION: [UP/DOWN]
CONFIDENCE: [0-100]
REGIME_STABILITY: [STABLE/TRANSITIONING/UNCERTAIN]
REASONING: [2-3 sentences incorporating regime context]
"""
```

### Regime History Formatting

```python
def format_regime_history(current_regime_id, regimes_df):
    """
    Create a concise summary of past regimes
    
    Focus on:
    - Previous 2-3 regimes
    - Key characteristics
    - Typical price behavior
    - Transition triggers
    
    Example output:
    "Previous regimes:
    
    Regime 6 (Macro Bear Market, Dec 2021 - Nov 2022):
    - Characteristics: Fed tightening, major exchange collapses
    - Typical behavior: Downward bias, high correlation with Nasdaq
    - Average 24h volatility: 3.2%
    - Transition trigger: FTX collapse capitulation
    
    Regime 5 (El Salvador Era, May 2021 - Nov 2021):
    - Characteristics: Nation-state adoption, retail FOMO return
    - Typical behavior: Strong uptrend, weekend pumps
    - Average 24h volatility: 4.1%
    - Transition trigger: China mining ban, leverage flush"
    """
    
    # Get 2-3 most recent regimes before current
    # Format each with key characteristics
    # Keep token count under 500
    
    pass

def get_current_regime_info(date, regimes_df):
    """
    Get regime that the given date falls into
    
    Returns:
        {
            'regime_id': int,
            'regime_name': str,
            'start_date': date,
            'description': str,
            'duration_days': int
        }
    """
    pass
```

### Regime Stability Detection

```python
def assess_regime_stability(recent_data, current_regime):
    """
    Provide context about whether current regime is stable
    
    Look for signs of transition:
    - Volatility spike
    - Volume anomaly
    - Correlation breaks
    - Price pattern divergence from regime norm
    
    This helps LLM know if it should consider regime change
    """
    pass
```

### Deliverable
- File: `llm_memory_prompts.py`
- Contains: PROMPT_WITH_MEMORY, regime formatting functions
- Enhanced context preparation functions

### Validation Checklist
- [ ] Prompt includes regime context clearly
- [ ] Historical regime info is concise (<500 tokens)
- [ ] Current regime characteristics are accurate
- [ ] Regime stability signals are included

---

## Task 11: Test LLM+Memory on 2024 Data

### Objective
Run the enhanced LLM with regime memory on the same test set, using identical sampling as Week 3.

### Implementation

```python
def predict_with_memory(date, price_data, news_data, regimes_df, model="gpt-4"):
    """
    Make prediction with regime memory
    
    Key differences from no-memory version:
    - Includes current regime info
    - Provides historical regime context
    - Asks about regime stability
    """
    
    # Get current regime for this date
    current_regime = get_current_regime_info(date, regimes_df)
    
    # Format regime history
    regime_history = format_regime_history(
        current_regime['regime_id'], 
        regimes_df
    )
    
    # Format recent data (same as before)
    formatted_price = format_price_data(price_data)
    formatted_news = format_news_events(news_data, date)
    
    # Assess regime stability
    stability_context = assess_regime_stability(price_data, current_regime)
    
    # Create enhanced prompt
    prompt = PROMPT_WITH_MEMORY.format(
        current_regime_name=current_regime['regime_name'],
        regime_start_date=current_regime['start_date'],
        regime_duration=current_regime['duration_days'],
        regime_description=current_regime['description'],
        regime_history=regime_history,
        price_data=formatted_price,
        news_events=formatted_news
    )
    
    # Call LLM API
    response = call_llm_api(prompt, model)
    
    # Parse response (now includes regime_stability field)
    prediction = parse_llm_memory_response(response)
    
    # Get actual outcome
    actual = get_actual_direction(date)
    
    return {
        'date': date,
        'regime_id': current_regime['regime_id'],
        'regime_name': current_regime['regime_name'],
        'prediction': prediction['direction'],
        'confidence': prediction['confidence'],
        'regime_stability': prediction['regime_stability'],
        'reasoning': prediction['reasoning'],
        'actual': actual,
        'correct': prediction['direction'] == actual
    }

def run_memory_evaluation(test_dates, regimes_df, model="gpt-4"):
    """
    Run LLM+memory predictions for all test dates
    
    Must use SAME dates as Week 3 for fair comparison
    """
    results = []
    
    for date in tqdm(test_dates):
        try:
            result = predict_with_memory(date, ..., regimes_df, model)
            results.append(result)
            time.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"Error on {date}: {e}")
            continue
    
    return pd.DataFrame(results)
```

### Critical Requirement

**USE THE EXACT SAME TEST DATES AS WEEK 3**

```python
# Load Week 3 test dates
week3_dates = pd.read_csv('results/llm_no_memory_predictions.csv')['date']

# Use these exact dates for Week 4
week4_results = run_memory_evaluation(week3_dates, regimes_df)
```

This ensures apples-to-apples comparison.

### Cost Estimation

```python
# Memory version has more tokens (regime context)
# Input: ~1200 tokens (vs 800 without memory)
# Output: ~250 tokens (includes regime_stability)
# Cost per prediction: ~$0.04-0.05

# For 365 daily predictions: ~$15-18
# For 52 weekly predictions: ~$2.50-3.50
```

### Deliverable
- File: `llm_with_memory.py`
- Saves results to: `results/llm_memory_predictions.csv`

### Validation Checklist
- [ ] Uses same test dates as Week 3
- [ ] Includes regime information in each prediction
- [ ] Parses regime_stability field correctly
- [ ] Reasoning shows regime awareness (qualitative check)

---

## Task 12: Compare Memory vs No-Memory Performance

### Objective
Quantify the improvement (or lack thereof) from adding regime memory.

### Direct Comparison Metrics

```python
def compare_memory_impact(memory_results, no_memory_results):
    """
    Head-to-head comparison on identical test dates
    """
    
    # Overall accuracy improvement
    acc_no_mem = (no_memory_results['correct']).mean()
    acc_mem = (memory_results['correct']).mean()
    improvement = acc_mem - acc_no_mem
    
    # Breakdown by regime
    regime_comparison = {}
    for regime_id in memory_results['regime_id'].unique():
        no_mem_regime = no_memory_results[
            no_memory_results['regime_id'] == regime_id
        ]
        mem_regime = memory_results[
            memory_results['regime_id'] == regime_id
        ]
        
        regime_comparison[regime_id] = {
            'no_memory_acc': no_mem_regime['correct'].mean(),
            'memory_acc': mem_regime['correct'].mean(),
            'improvement': mem_regime['correct'].mean() - no_mem_regime['correct'].mean(),
            'count': len(mem_regime)
        }
    
    # Statistical significance (McNemar's test)
    from statsmodels.stats.contingency_tables import mcnemar
    
    # Create contingency table
    both_correct = ((memory_results['correct']) & (no_memory_results['correct'])).sum()
    mem_correct_only = ((memory_results['correct']) & (~no_memory_results['correct'])).sum()
    no_mem_correct_only = ((~memory_results['correct']) & (no_memory_results['correct'])).sum()
    both_wrong = ((~memory_results['correct']) & (~no_memory_results['correct'])).sum()
    
    table = [[both_correct, mem_correct_only],
             [no_mem_correct_only, both_wrong]]
    
    result = mcnemar(table, exact=False)
    
    return {
        'overall_improvement': improvement,
        'pct_improvement': (improvement / acc_no_mem) * 100,
        'regime_breakdown': regime_comparison,
        'statistical_significance': {
            'p_value': result.pvalue,
            'is_significant': result.pvalue < 0.05
        }
    }
```

### Qualitative Analysis

```python
def analyze_reasoning_quality(memory_results):
    """
    Manual review of reasoning field
    
    Questions to answer:
    1. Does reasoning actually reference regime context?
    2. Is regime awareness helping or just adding noise?
    3. Are there cases where regime context led to better prediction?
    4. Are there cases where regime context misled?
    
    Sample 20-30 predictions for manual review
    """
    
    # Sample correct predictions with memory (that no-memory got wrong)
    improved_by_memory = memory_results[
        (memory_results['correct']) & 
        (~no_memory_results['correct'])
    ].sample(min(15, len(...)))
    
    # Sample incorrect predictions with memory (that no-memory got right)
    worsened_by_memory = memory_results[
        (~memory_results['correct']) & 
        (no_memory_results['correct'])
    ].sample(min(15, len(...)))
    
    # Save for manual review
    review_df = pd.concat([
        improved_by_memory.assign(category='improved'),
        worsened_by_memory.assign(category='worsened')
    ])
    
    review_df.to_csv('results/reasoning_quality_review.csv')
    
    return review_df
```

### Regime Stability Analysis

```python
def analyze_regime_stability_predictions(memory_results):
    """
    Check if regime_stability field is informative
    
    Questions:
    - When LLM says "TRANSITIONING", is accuracy different?
    - Can LLM detect regime stress before official transition?
    """
    
    stability_performance = memory_results.groupby('regime_stability').agg({
        'correct': 'mean',
        'confidence': 'mean'
    })
    
    return stability_performance
```

### Deliverable Format

Create: `memory_comparison_results.json`

```json
{
  "experiment": "LLM Memory Impact Analysis",
  "test_period": "2024-01-01 to 2024-12-31",
  "models_compared": ["GPT-4 No Memory", "GPT-4 With Memory"],
  
  "overall_results": {
    "no_memory_accuracy": 0.XX,
    "memory_accuracy": 0.XX,
    "absolute_improvement": +0.XX or -0.XX,
    "percent_improvement": "+X.X%",
    "statistical_significance": {
      "p_value": 0.XX,
      "is_significant": true or false
    }
  },
  
  "by_regime": {
    "Regime 6": {
      "no_memory_acc": 0.XX,
      "memory_acc": 0.XX,
      "improvement": +0.XX,
      "count": 120
    },
    "Regime 7": {
      "no_memory_acc": 0.XX,
      "memory_acc": 0.XX,
      "improvement": +0.XX,
      "count": 245
    }
  },
  
  "regime_stability_analysis": {
    "STABLE": {"accuracy": 0.XX, "count": 250},
    "TRANSITIONING": {"accuracy": 0.XX, "count": 80},
    "UNCERTAIN": {"accuracy": 0.XX, "count": 35}
  },
  
  "qualitative_findings": [
    "Memory helped most during regime transitions",
    "Reasoning quality improved with context",
    "Some cases of overfitting to historical patterns"
  ],
  
  "cost_comparison": {
    "no_memory_cost_usd": 13.50,
    "memory_cost_usd": 17.80,
    "cost_per_accuracy_point": "XX.XX USD per 1% accuracy gain"
  }
}
```

### Visualizations

Create in `results/memory_comparison_plots/`:

1. **Accuracy Comparison**: Bar chart (Baseline LSTM | LLM No Memory | LLM With Memory)
2. **Improvement by Regime**: Bar chart showing where memory helps most
3. **Stability vs Accuracy**: Scatter plot (regime_stability predictions vs actual accuracy)
4. **Case Studies**: 2-3 annotated examples where memory made the difference

### Deliverable
- File: `compare_memory_impact.py`
- File: `memory_comparison_results.json`
- File: `results/reasoning_quality_review.csv` (for manual inspection)
- Folder: `results/memory_comparison_plots/`

### Validation Checklist
- [ ] Comparison uses identical test dates
- [ ] Statistical significance properly calculated
- [ ] Regime breakdown identifies where memory helps/hurts
- [ ] Qualitative analysis samples interesting cases
- [ ] Cost-benefit analysis included

---

## End of Week 4 Deliverables

You should have:
1. `llm_memory_prompts.py` - Enhanced prompts with regime context
2. `llm_with_memory.py` - Memory-enhanced prediction system
3. `results/llm_memory_predictions.csv` - Raw predictions with memory
4. `compare_memory_impact.py` - Comparison analysis
5. `memory_comparison_results.json` - Key findings
6. `results/memory_comparison_plots/` - Visualizations
7. `results/reasoning_quality_review.csv` - Samples for manual review

**Key Question Answered**: Does adding regime memory improve LLM predictions? By how much? In which regimes?

---

## Notes for Claude Code

- Ensure regime context is accurate for each date
- Watch token counts - regime history can be verbose
- Consider caching regime info to reduce redundant API calls
- Save all reasoning text - valuable for paper examples
- If improvement is negative, that's OK - report honestly
- The regime_stability field might be noisy - that's valuable data
- Manual review of reasoning is critical - schedule time for this
