# Week 5: Regime Detection Evaluation

## Overview
Test if LLMs can detect regime changes in real-time, which is critical for adaptive systems. This validates the core hypothesis about concept drift detection.

---

## Task 13: Create Regime Change Detection Prompt

### Objective
Design a prompt that asks the LLM to identify if the market has transitioned to a new regime.

### Regime Detection Prompt

```python
REGIME_DETECTION_PROMPT = """You are analyzing Bitcoin market dynamics to detect regime changes.

CURRENT CONTEXT:
Current believed regime: {current_regime_name}
Regime started: {regime_start_date}
Days since regime start: {days_elapsed}

RECENT 30-DAY PRICE BEHAVIOR:
{price_summary_30d}

RECENT NEWS AND EVENTS:
{recent_events}

REGIME CHARACTERISTICS (Expected):
{expected_characteristics}

Your task: Determine if the market has transitioned to a NEW regime, or if the current regime is still intact.

Consider:
1. Has price behavior diverged from regime norms?
2. Have fundamentals changed (regulatory, adoption, macro)?
3. Is volatility pattern different than regime baseline?
4. Have correlations shifted (e.g., decoupling from stocks)?
5. Are there early warning signs of regime change?

Provide your assessment in this exact format:
REGIME_STATUS: [INTACT/TRANSITIONING/NEW_REGIME]
CONFIDENCE: [0-100]
DETECTED_REGIME: [If NEW_REGIME, name it; otherwise "N/A"]
TRANSITION_DATE: [Best estimate of when transition occurred, format YYYY-MM-DD]
EVIDENCE: [3-5 bullet points of evidence supporting your conclusion]
NEW_CHARACTERISTICS: [If new regime, describe its key characteristics]
"""
```

### Supporting Functions

```python
def prepare_regime_detection_data(test_date, lookback_days=30):
    """
    Prepare data for regime detection at a specific date
    
    Args:
        test_date: Date to test regime detection
        lookback_days: How much history to provide (30 days recommended)
    
    Returns:
        Dict with all context needed for prompt
    """
    
    # Get price data for last 30 days
    price_data = get_price_data(
        start=test_date - timedelta(days=lookback_days),
        end=test_date
    )
    
    # Summarize price behavior
    price_summary = {
        'return': (price_data['close'].iloc[-1] / price_data['close'].iloc[0] - 1) * 100,
        'volatility': price_data['close'].pct_change().std() * 100,
        'trend': 'upward' if price_data['close'].iloc[-1] > price_data['close'].iloc[0] else 'downward',
        'volume_trend': 'increasing' if price_data['volume'].iloc[-10:].mean() > price_data['volume'].iloc[-30:-10].mean() else 'decreasing'
    }
    
    # Get recent news
    news = get_news_events(
        start=test_date - timedelta(days=lookback_days),
        end=test_date
    )
    
    # Get expected regime characteristics (what should be true if regime intact)
    current_regime = get_regime_at_date(test_date)
    
    return {
        'test_date': test_date,
        'current_regime_name': current_regime['regime_name'],
        'regime_start_date': current_regime['start_date'],
        'days_elapsed': (test_date - current_regime['start_date']).days,
        'price_summary_30d': price_summary,
        'recent_events': news,
        'expected_characteristics': current_regime['description']
    }

def format_price_summary_30d(price_summary):
    """
    Format 30-day price behavior for the prompt
    
    Example output:
    "30-day performance:
    - Total return: -15.3%
    - Volatility: 3.8% (elevated)
    - Trend: Downward with lower highs
    - Volume: Declining 
    - Key levels: Broke support at $42k, now testing $38k"
    """
    pass
```

### Deliverable
- File: `regime_detection.py`
- Contains: detection prompt, data preparation, response parsing

### Validation Checklist
- [ ] Prompt clearly asks for regime status
- [ ] Provides enough context (30 days recommended)
- [ ] Output format is structured
- [ ] Can handle edge cases (very early in regime, high uncertainty)

---

## Task 14: Test Regime Detection on Known Transitions

### Objective
Test the LLM's regime detection ability on the 7 known regime transitions from your manual labels.

### Test Dates Selection

```python
# Your 7 regime transitions (from week1_data_collection.md):
GROUND_TRUTH_TRANSITIONS = [
    {
        'date': '2018-02-01',
        'from_regime': 'Retail Mania 2017',
        'to_regime': 'Crypto Winter',
        'trigger': 'Market crash, regulatory FUD'
    },
    {
        'date': '2019-04-01',
        'from_regime': 'Crypto Winter',
        'to_regime': 'Institutional Accumulation',
        'trigger': 'Accumulation phase begins'
    },
    {
        'date': '2020-03-01',
        'from_regime': 'Institutional Accumulation',
        'to_regime': 'COVID Liquidity Era',
        'trigger': 'COVID crash and recovery'
    },
    {
        'date': '2021-05-01',
        'from_regime': 'COVID Liquidity Era',
        'to_regime': 'El Salvador / Mature Market',
        'trigger': 'China mining ban, institutional maturity'
    },
    {
        'date': '2021-12-01',
        'from_regime': 'El Salvador / Mature Market',
        'to_regime': 'Macro Bear Market',
        'trigger': 'Fed tightening begins'
    },
    {
        'date': '2022-12-01',
        'from_regime': 'Macro Bear Market',
        'to_regime': 'ETF Anticipation',
        'trigger': 'FTX capitulation, bottom formation'
    }
]
```

### Testing Strategy

For each transition, test at multiple time points:

```python
def test_transition_detection(transition_info):
    """
    Test LLM detection at multiple points around transition
    
    Test windows:
    - 30 days before transition (should say INTACT)
    - Transition date (should detect TRANSITIONING or NEW_REGIME)
    - 30 days after transition (should confirm NEW_REGIME)
    - 60 days after transition (should say INTACT in new regime)
    """
    
    transition_date = transition_info['date']
    test_points = [
        transition_date - timedelta(days=30),  # Before
        transition_date,                        # At transition
        transition_date + timedelta(days=30),   # After
        transition_date + timedelta(days=60)    # Confirmed
    ]
    
    results = []
    for test_date in test_points:
        # Prepare data for this date
        context = prepare_regime_detection_data(test_date)
        
        # Call LLM
        detection = detect_regime_change(context)
        
        # Record result
        results.append({
            'transition': transition_info['to_regime'],
            'test_date': test_date,
            'days_from_transition': (test_date - transition_date).days,
            'llm_status': detection['regime_status'],
            'llm_confidence': detection['confidence'],
            'llm_detected_regime': detection['detected_regime'],
            'llm_transition_date': detection['transition_date'],
            'evidence': detection['evidence'],
            'ground_truth_regime': get_regime_at_date(test_date)['regime_name']
        })
    
    return results

def run_all_transition_tests():
    """
    Test all 6 transitions with 4 time points each = 24 tests
    """
    all_results = []
    
    for transition in GROUND_TRUTH_TRANSITIONS:
        print(f"Testing transition: {transition['to_regime']}")
        results = test_transition_detection(transition)
        all_results.extend(results)
        time.sleep(2)  # Rate limiting
    
    return pd.DataFrame(all_results)
```

### Evaluation Metrics

```python
def evaluate_detection_performance(results_df):
    """
    Measure how well LLM detects regime changes
    """
    
    metrics = {}
    
    # 1. Detection accuracy at transition point
    # (did it detect change when transition actually happened?)
    at_transition = results_df[results_df['days_from_transition'] == 0]
    detected_at_transition = (at_transition['llm_status'].isin(['TRANSITIONING', 'NEW_REGIME'])).mean()
    metrics['detection_rate_at_transition'] = detected_at_transition
    
    # 2. False positive rate before transition
    # (did it falsely detect change 30 days before?)
    before_transition = results_df[results_df['days_from_transition'] == -30]
    false_positives = (before_transition['llm_status'] == 'NEW_REGIME').mean()
    metrics['false_positive_rate'] = false_positives
    
    # 3. Confirmation rate after transition
    # (did it confirm new regime 30-60 days after?)
    after_transition = results_df[results_df['days_from_transition'] >= 30]
    confirmed = (after_transition['llm_status'].isin(['INTACT', 'NEW_REGIME'])).mean()
    metrics['confirmation_rate'] = confirmed
    
    # 4. Detection lag (how early did it detect?)
    # Parse LLM's estimated transition date vs ground truth
    detection_lags = []
    for idx, row in results_df[results_df['days_from_transition'] == 0].iterrows():
        if pd.notna(row['llm_transition_date']):
            actual_transition = row['test_date']
            estimated_transition = pd.to_datetime(row['llm_transition_date'])
            lag_days = (estimated_transition - actual_transition).days
            detection_lags.append(abs(lag_days))
    
    metrics['avg_detection_lag_days'] = np.mean(detection_lags) if detection_lags else None
    
    # 5. Regime naming accuracy
    # (when it detects new regime, does it give it a reasonable name?)
    # This requires manual review
    
    return metrics
```

### Qualitative Analysis

```python
def analyze_detection_evidence(results_df):
    """
    Review the evidence LLM provides for its detections
    
    Save examples of:
    - Correct early detection (caught it before official date)
    - Correct detection (caught it at transition)
    - Missed detection (didn't catch it)
    - False alarm (detected change when none occurred)
    """
    
    # Sample interesting cases
    early_detection = results_df[
        (results_df['days_from_transition'] == 0) & 
        (results_df['llm_status'] == 'NEW_REGIME')
    ]
    
    missed_detection = results_df[
        (results_df['days_from_transition'] == 0) & 
        (results_df['llm_status'] == 'INTACT')
    ]
    
    false_alarms = results_df[
        (results_df['days_from_transition'] == -30) & 
        (results_df['llm_status'] == 'NEW_REGIME')
    ]
    
    # Save for manual review
    examples = pd.concat([
        early_detection.assign(category='correct_detection'),
        missed_detection.assign(category='missed'),
        false_alarms.assign(category='false_alarm')
    ])
    
    examples[['transition', 'test_date', 'llm_status', 'evidence', 'category']].to_csv(
        'results/detection_evidence_review.csv'
    )
    
    return examples
```

### Deliverable
- File: `test_regime_detection.py`
- File: `results/regime_detection_results.csv` (all 24 tests)
- File: `results/detection_evidence_review.csv` (interesting cases)

### Validation Checklist
- [ ] All 6 transitions tested at 4 time points each
- [ ] LLM responses parsed correctly
- [ ] Evidence field captured for review
- [ ] Results aligned with ground truth dates

---

## Task 15: Compare LLM vs Statistical Drift Detection

### Objective
Compare LLM's regime detection against traditional statistical methods.

### Statistical Baselines

```python
from ruptures import Pelt, Binseg
from scipy import stats

def statistical_changepoint_detection(price_series):
    """
    Detect changepoints using statistical methods
    
    Methods:
    1. PELT (Pruned Exact Linear Time)
    2. CUSUM (Cumulative Sum Control Chart)
    3. Bollinger Band breaches
    """
    
    # PELT changepoint detection
    model = "rbf"
    algo = Pelt(model=model, min_size=24*7, jump=1)  # Min 7 days
    algo.fit(price_series.values)
    changepoints = algo.predict(pen=10)
    
    return changepoints

def compare_detection_methods(ground_truth_transitions):
    """
    Compare LLM vs statistical methods
    
    For each ground truth transition:
    - Did LLM detect it?
    - Did PELT detect it?
    - Which detected first?
    - Which had fewer false positives?
    """
    
    comparison = []
    
    for transition in ground_truth_transitions:
        # LLM detection (from Task 14 results)
        llm_detected = check_llm_detection(transition)
        
        # Statistical detection
        window_start = transition['date'] - timedelta(days=60)
        window_end = transition['date'] + timedelta(days=30)
        price_data = get_price_data(window_start, window_end)
        
        stat_changepoints = statistical_changepoint_detection(price_data['close'])
        stat_detected = any(
            abs((price_data.index[cp] - transition['date']).days) < 14 
            for cp in stat_changepoints
        )
        
        comparison.append({
            'transition': transition['to_regime'],
            'date': transition['date'],
            'llm_detected': llm_detected['detected'],
            'llm_lag_days': llm_detected['lag_days'],
            'stat_detected': stat_detected,
            'stat_changepoints_count': len(stat_changepoints),
            'llm_better': llm_detected['detected'] and (not stat_detected or llm_detected['lag_days'] < 0)
        })
    
    return pd.DataFrame(comparison)
```

### Analysis

```python
def summarize_comparison(comparison_df):
    """
    Overall comparison summary
    """
    
    summary = {
        'llm_detection_rate': comparison_df['llm_detected'].mean(),
        'stat_detection_rate': comparison_df['stat_detected'].mean(),
        'llm_avg_lag': comparison_df['llm_lag_days'].mean(),
        'llm_won': comparison_df['llm_better'].sum(),
        'stat_won': (~comparison_df['llm_better']).sum(),
    }
    
    return summary
```

### Deliverable Format

Create: `regime_detection_results.json`

```json
{
  "experiment": "Regime Change Detection",
  "ground_truth_transitions": 6,
  "test_points_per_transition": 4,
  "total_tests": 24,
  
  "llm_performance": {
    "detection_rate_at_transition": 0.XX,
    "false_positive_rate": 0.XX,
    "confirmation_rate": 0.XX,
    "avg_detection_lag_days": X.X
  },
  
  "statistical_baseline": {
    "detection_rate": 0.XX,
    "false_positive_count": X
  },
  
  "comparison": {
    "llm_detected": 5,
    "stat_detected": 4,
    "both_detected": 3,
    "neither_detected": 1,
    "llm_superior": true or false
  },
  
  "qualitative_findings": [
    "LLM provides interpretable explanations for detections",
    "Statistical methods faster but noisier",
    "LLM better at incorporating news/events",
    "LLM missed X transition due to Y"
  ],
  
  "cost": {
    "llm_api_calls": 24,
    "estimated_cost_usd": 1.20
  }
}
```

### Visualizations

Create in `results/regime_detection_plots/`:

1. **Detection Timeline**: Mark ground truth transitions, LLM detections, statistical detections
2. **Detection Accuracy**: Bar chart comparing methods
3. **Evidence Examples**: Text display of 3-4 best LLM detection explanations
4. **Confusion Matrix**: Detected vs Missed for both methods

### Deliverable
- File: `compare_detection_methods.py`
- File: `regime_detection_results.json`
- Folder: `results/regime_detection_plots/`

### Validation Checklist
- [ ] All 6 transitions tested
- [ ] Statistical baseline implemented correctly
- [ ] Fair comparison (same time windows)
- [ ] LLM explanations saved for paper examples
- [ ] Clear conclusion about which method is better

---

## End of Week 5 Deliverables

You should have:
1. `regime_detection.py` - Detection prompt and logic
2. `test_regime_detection.py` - Test on 6 transitions
3. `results/regime_detection_results.csv` - All test results
4. `results/detection_evidence_review.csv` - Evidence samples
5. `compare_detection_methods.py` - LLM vs statistical
6. `regime_detection_results.json` - Summary metrics
7. `results/regime_detection_plots/` - Visualizations

**Key Questions Answered**: 
- Can LLMs detect regime changes in real-time?
- Are they better than statistical methods?
- Do they provide useful explanations?

---

## Notes for Claude Code

- Regime detection is qualitative - expect variability
- LLM might detect "micro-regimes" not in your labels - that's OK
- Save all evidence text - it's gold for the paper
- Don't expect 100% detection rate - even humans disagree on exact transition dates
- The goal is to show LLMs can detect + explain, not that they're perfect
- If LLM detects transitions you didn't label, investigate - might be real
- Token usage is lower here (24 tests) - can use more expensive models if needed
