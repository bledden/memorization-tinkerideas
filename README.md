# Memorization Empirical Study

Empirically validate theoretical claims about information acquisition rates in supervised vs reinforcement learning, as proposed in the "LoRA without regret" blog post. This project was developed as part of the [Thinking Machines Lab Featured Projects](https://github.com/thinking-machines-lab/tinker-project-ideas).

## Goal

Test the key hypotheses from information theory:
- **Supervised learning** receives log(n) bits/episode (full target) → converges in O(1) episodes
- **RL (binary reward)** receives O(1) bits/episode → converges in O(n) episodes

## Key Findings

| Research Question | Answer |
|-------------------|--------|
| **Does supervised learning receive log(n) bits/episode?** | **Yes** - Converges in exactly 2 episodes regardless of problem size |
| **Does RL receive O(1) bits/episode?** | **Yes** - Episodes scale as n^0.89 (R²=0.967) |
| **Does shaped reward help RL?** | **No** - RL-Step fails completely due to reward hacking |
| **Can RL use lower-rank LoRA than supervised?** | **Inconclusive** - LLM experiment failed to converge |

### MLP Results (10-seed run) - SUCCESS

| N | Entropy | Supervised | RL-EoE | RL-Step |
|---|:-------:|:----------:|:------:|:-------:|
| 10 | 3.3 bits | **2** [2.0, 2.0] | 19 [11.6, 26.4] | 7,004 |
| 25 | 4.6 bits | **2** [2.0, 2.0] | 27 [14.3, 39.7] | 9,002 |
| 50 | 5.6 bits | **2** [2.0, 2.0] | 48 [16.0, 80.0] | timeout |
| 100 | 6.6 bits | **2** [2.0, 2.0] | 129 [44.1, 213.9] | timeout |
| 250 | 8.0 bits | **2** [2.0, 2.0] | 206 [64.1, 347.9] | timeout |
| 500 | 9.0 bits | **2** [2.0, 2.0] | 599 [304.1, 893.9] | timeout |

*95% confidence intervals in brackets*

**Key insight**: The MLP experiment **validated the information-theoretic predictions** with high statistical rigor:
- Supervised converges in constant time (2 episodes) - matches O(1) prediction
- RL-EoE scales as n^0.89 with R²=0.967 - close to theoretical n^1.0
- All comparisons: Hedges' g > 1.3 (large effect), p < 0.005

### Theoretical vs Actual

| N | Supervised (actual/theory) | RL-EoE (actual/info-min/random) |
|---|:--------------------------:|:-------------------------------:|
| 10 | 2 / 1 | 19 / 4 / 5 |
| 100 | 2 / 1 | 129 / 7 / 50 |
| 500 | 2 / 1 | 599 / 9 / 250 |

The ~10x gap between supervised and RL validates the log(n) vs 1 bit/episode theory.

### LoRA Rank Experiment (LLM) - FAILED

| Rank | Supervised | RL |
|:----:|:----------:|:--:|
| 1 | 0% | 10% |
| 2-32 | 0% | 0-10% |

**Total: 3/120 runs converged (2.5%)** - Neither method learned the task.

**Root cause**: Experimental setup, not theory failure:
- Learning rate 1e-4 too conservative for LoRA
- Max 500 episodes insufficient for N=100
- Task difficulty (6.6 bits) too hard for 1B model

See [docs/MEMORIZATION_FINAL_REPORT.md](docs/MEMORIZATION_FINAL_REPORT.md) for V2 recommendations.

## Method

```
Experiment 1: MLP Episode Count (CPU, free)
    Task: Memorize random target in [1, N]
    Methods: Supervised vs RL-EoE vs RL-Step
    N values: 10, 25, 50, 100, 250, 500
    Seeds: 10 per condition
    Statistics: 95% CI, Hedges' g, Holm-Bonferroni correction

Experiment 2: LLM LoRA Rank Sweep (Tinker, ~$30-50)
    Model: Llama-3.2-1B
    Task: Same memorization, N=100
    Ranks: 1, 2, 4, 8, 16, 32
    Goal: Find minimum viable rank for each method
```

## Cost Estimate

| Experiment | Platform | Cost |
|------------|----------|------|
| MLP scaling (10 seeds × 6 N values × 3 methods) | Local CPU | Free |
| LoRA rank sweep (10 seeds × 6 ranks × 2 methods) | Tinker | ~$30-50 |

---

## Running the Experiments

### Prerequisites

- Python 3.10+
- [Tinker API key](https://thinkingmachines.ai/tinker/) (for LLM experiments only)

### Setup

```bash
# Install dependencies
pip install -r requirements.txt

# For LLM experiments, set up API key
cp .env.example .env
# Edit .env and add your TINKER_API_KEY
```

### Run MLP Experiments

```bash
cd src

# Quick test (2 seeds, N=10 only)
python run_experiments.py --experiment quick --n-seeds 2

# Full scaling experiment (reproduces paper results)
python run_experiments.py --experiment scaling --n-seeds 10

# Learning rate sensitivity analysis
python run_experiments.py --experiment learning_rate --n-seeds 10
```

### Run LoRA Rank Sweep

```bash
cd src

# Run LoRA rank experiment (requires Tinker API)
python lora_rank_experiment.py

# Resume from checkpoint if interrupted
python lora_rank_experiment.py  # Auto-resumes from checkpoint.json
```

## Project Structure

```
memorization-study/
├── src/                        # Source code
│   ├── environment.py          # MLP memorization environment
│   ├── model.py                # Neural network model
│   ├── config.py               # Configuration dataclasses
│   ├── run_experiments.py      # MLP experiment runner
│   ├── lora_rank_experiment.py # LLM LoRA sweep (Tinker)
│   ├── analyze_results.py      # Result analysis
│   ├── base.py                 # Base trainer class
│   ├── supervised.py           # Supervised trainer
│   ├── rl_eoe.py               # REINFORCE trainer
│   └── rl_step.py              # Shaped reward RL trainer
├── docs/                       # Documentation
│   ├── MEMORIZATION_FINAL_REPORT.md  # Complete experiment history
│   ├── MLP_EXPERIMENT_RESULTS.md     # Full statistical analysis
│   └── archive/                      # V1 LoRA results
├── outputs/                    # Generated results (gitignored)
├── requirements.txt
└── .env.example
```

## References

- [LoRA without regret](https://thinking-machines.ghost.io/lora-without-regret/) - Theoretical framework
- [Project Specification](https://github.com/thinking-machines-lab/tinker-project-ideas/blob/main/memorization-empirical-study.md)
- [Tinker API](https://thinkingmachines.ai/tinker/)
- [PEFT: Parameter-Efficient Fine-Tuning](https://github.com/huggingface/peft)
