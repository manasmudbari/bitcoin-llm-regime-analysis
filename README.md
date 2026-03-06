# Adaptive Memory for LLM-Based Time Series Analysis
### A Case Study on Bitcoin Regime Detection

[![Where to Begin](https://img.shields.io/badge/Where%20to%20Begin-REPRODUCE.md-blue?style=for-the-badge&logo=readthedocs)](REPRODUCE.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-yellow?style=for-the-badge&logo=python)](requirements.txt)
[![Model: gpt-4o-mini](https://img.shields.io/badge/LLM-gpt--4o--mini-orange?style=for-the-badge&logo=openai)](llm_prompts.py)

> **New here?** Start with **[REPRODUCE.md](REPRODUCE.md)** — it walks you through every step, estimated time, and cost to reproduce all results from scratch.

---

Research code for the paper:
> *"Adaptive Memory for LLM-Based Time Series Analysis: A Case Study on Bitcoin Regime Detection"*
> Manas Mudbari & Chandan Bhagat — engrXiv preprint, 2025

---

## Overview

This repository tests whether LLMs equipped with **adaptive memory** can detect
and explain Bitcoin market regime changes better than traditional statistical methods.

**Key findings:**
- All methods achieve ~50% accuracy on 24h price prediction (near-random)
- LLM detects **3/6 regime transitions** (50%) with **0% false positive rate**
- CUSUM detects more transitions (83%) but provides **zero explanation**
- Similarity-based memory is the best-performing LLM variant
- LLMs add value through **explainable drift attribution**, not prediction accuracy

---

## Repository Structure

```
├── data/
│   ├── bitcoin_ohlcv_hourly.csv       # 2017-2024 hourly OHLCV
│   ├── bitcoin_news_events.csv        # 50 major news events
│   └── bitcoin_regimes.csv            # 8 labeled market regimes
├── memory/
│   ├── regime_memory.py               # Memory Type 1: regime context
│   ├── news_memory.py                 # Memory Type 2: weighted news
│   ├── similarity_memory.py           # Memory Type 3: cosine similarity
│   └── relative_memory.py             # Memory Type 4: rolling feedback
├── results/                           # All CSV/JSON outputs and plots
├── paper/                             # LaTeX source → main.pdf
├── baseline_lstm.py                   # LSTM training
├── evaluate_baseline.py               # LSTM evaluation + plots
├── llm_prompts.py                     # Prompt templates
├── llm_no_memory.py                   # Week 3: LLM no memory
├── llm_with_memory.py                 # Week 4: LLM + memory variants
├── evaluate_llm_with_memory.py        # Week 4: evaluation
├── bootstrap_analysis.py             # Statistical significance
├── llm_multiseed_runner.py            # Multi-seed robustness
├── lstm_multiseed_runner.py           # LSTM multi-seed
├── regime_detection.py                # Week 5: detection prompt + logic
├── test_regime_detection.py           # Week 5: 24 transition tests
└── compare_detection_methods.py       # Week 5: LLM vs statistical
```

---

## Setup

```bash
git clone https://github.com/[author]/bitcoin-llm-regime-analysis
cd bitcoin-llm-regime-analysis
pip install -r requirements.txt
export OPENAI_API_KEY="your-key-here"
```

## Quick Start

```bash
# 1. Train LSTM baseline
python baseline_lstm.py
python evaluate_baseline.py

# 2. Run LLM no-memory baseline
python llm_no_memory.py
python evaluate_llm_no_memory.py

# 3. Run all 4 memory variants
python llm_with_memory.py
python evaluate_llm_with_memory.py

# 4. Statistical analysis
python bootstrap_analysis.py
python llm_multiseed_runner.py

# 5. Regime detection
python test_regime_detection.py
python compare_detection_methods.py

# 6. Generate paper tables
python generate_results_table.py
```

See [REPRODUCE.md](REPRODUCE.md) for full step-by-step instructions.

---

## Results Summary

| Method | Accuracy (mean ± std) | 95% CI |
|---|---|---|
| LSTM Baseline | 50.8% ± 0.7% | [49.0, 52.6] |
| LLM No Memory | 50.1% ± 1.2% | [47.2, 53.0] |
| LLM + Similarity | 49.9% ± 1.1% | [47.2, 52.6] |
| LLM + Relative | 49.1% ± 0.8% | [47.2, 51.0] |
| LLM + News | 49.2% ± 0.2% | [48.8, 49.6] |
| LLM + Regime | 49.0% ± 0.1% | [48.6, 49.3] |

| Regime Detection | Rate | False Positive Rate |
|---|---|---|
| CUSUM | 83% | N/A |
| LLM (gpt-4o-mini) | 50% | **0%** |
| BinSeg | 33% | N/A |
| Bollinger Bands | 17% | N/A |

---

## Citation

```bibtex
@article{mudbari2025adaptive,
  title={Adaptive Memory for LLM-Based Time Series Analysis:
         A Case Study on Bitcoin Regime Detection},
  author={Mudbari, Manas and Bhagat, Chandan},
  journal={engrXiv preprint},
  doi={10.31224/XXXXX},
  url={https://engrxiv.org/preprint/XXXXX},
  year={2025}
}
```

## License

MIT License — see [LICENSE](LICENSE)
