# Reproduction Guide

Complete instructions to reproduce all results from scratch.

## Requirements

- Python 3.11+
- OpenAI API key (gpt-4o-mini access)
- ~8 GB RAM for LSTM training
- ~$5 USD in OpenAI API credits for full pipeline

## Installation

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"
```

## Expected Runtime

| Step | Time | Cost |
|---|---|---|
| LSTM training (1 seed) | ~15 min (CPU) | $0 |
| LSTM multi-seed (3 seeds) | ~45 min | $0 |
| LLM no-memory (731 predictions) | ~35 min | ~$0.18 |
| LLM 4 memory variants | ~2.5 hrs | ~$0.92 |
| LLM multi-seed (3 seeds × 5 configs) | ~8.5 hrs | ~$2.76 |
| Regime detection (24 calls) | ~3 min | ~$0.02 |
| **Total** | **~12 hrs** | **~$4.40** |

## Step-by-Step

### Week 2: LSTM Baseline
```bash
python baseline_lstm.py          # trains model, saves trained_lstm_model.pt
python evaluate_baseline.py      # generates results/baseline_plots/
python lstm_multiseed_runner.py  # 3 seeds → lstm_multiseed_results.json
```

### Week 3: LLM No Memory
```bash
python llm_no_memory.py                    # ~35 min, saves results/llm_no_memory_predictions.csv
python evaluate_llm_no_memory.py           # generates results/llm_no_memory_plots/
python llm_multiseed_runner.py --memory no_memory  # 3 seeds
```

### Week 4: LLM with Memory
```bash
python llm_with_memory.py                  # ~2.5 hrs for all 4 variants
python llm_with_memory.py --memory regime  # or run one at a time
python evaluate_llm_with_memory.py         # generates results/llm_memory_plots/
python llm_multiseed_runner.py             # 3 seeds × 4 variants (~8.5 hrs)
python bootstrap_analysis.py              # CIs + McNemar tests
```

### Week 5: Regime Detection
```bash
python test_regime_detection.py      # 24 API calls, ~3 min
python compare_detection_methods.py  # no API calls, statistical comparison
```

### Week 6: Paper
```bash
python generate_results_table.py     # generates paper/tables/
# paper/main.tex → compile with pdflatex or upload to Overleaf
```

## Resuming Interrupted Runs

All LLM runners support resuming — they save predictions incrementally and skip
already-completed timestamps on re-run. Simply re-run the same command.

## Troubleshooting

**API rate limit errors**: Increase `RATE_LIMIT_S` in the script (default: 1.0s)

**LSTM out of memory**: Reduce `BATCH_SIZE` in `baseline_lstm.py` (default: 64)

**PELT too slow**: The implementation uses BinSeg with `l2` cost for speed.
If you want exact PELT with `rbf`, reduce the dataset to daily resolution first.

## Verified Environment

```
Python        3.11
torch         2.x
openai        2.24.0
ruptures      1.1.10
scikit-learn  1.x
pandas        2.x
```
