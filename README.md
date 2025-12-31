# Memorization Empirical Study

Empirically validate theoretical claims about information acquisition rates in supervised vs reinforcement learning, as proposed in the "LoRA without regret" blog post. This project was developed as part of the [Thinking Machines Lab Featured Projects](https://github.com/thinking-machines-lab/tinker-project-ideas).

## Goal

Test the key hypotheses:
1. **Supervised learning** receives log(n) bits/episode → converges in O(1) episodes
2. **RL (binary reward)** receives O(1) bits/episode → converges in O(n) episodes

## Key Findings

| Research Question | Answer |
|-------------------|--------|
| **Does supervised learning receive log(n) bits/episode?** | **Yes** - Converges in ~2 episodes (≈1 theoretically) |
| **Does RL receive O(1) bits/episode?** | **Yes** - Episodes scale as n^0.89 (between theory and random) |
| **Can RL use lower-rank LoRA than supervised?** | **Inconclusive** - LLM experiment failed to converge |

### Results (10-seed run, MLP)

| N | Entropy | Supervised | RL-EoE | RL-Step |
|---|:-------:|:----------:|:------:|:-------:|
| 10 | 3.3 bits | **2** | 19 | 7,004 |
| 100 | 6.6 bits | **2** | 129 | timeout |
| 500 | 9.0 bits | **2** | 599 | timeout |

**Key insight**: The MLP experiment validated the information-theoretic predictions. Supervised converges in constant time regardless of problem size. RL-EoE scales as n^0.89 (R²=0.967). RL-Step with shaped rewards fails due to reward hacking.

### LoRA Rank Experiment (Failed)

| Rank | Supervised Conv. | RL Conv. |
|:----:|:----------------:|:--------:|
| 1-32 | 0-10% | 0-10% |

**Total: 3/120 runs converged (2.5%)** - Experimental setup issues (LR too low, max episodes insufficient), not theory failure.

See [docs/MEMORIZATION_FINAL_REPORT.md](docs/MEMORIZATION_FINAL_REPORT.md) for the complete experiment history and V2 recommendations.

## Method

```
Task: Memorize random target in [1, N]

Experiment 1: MLP Episode Count
    Compare: Supervised vs RL-EoE vs RL-Step
    Measure: Episodes to convergence
    N values: 10, 25, 50, 100, 250, 500

Experiment 2: LLM LoRA Rank Sweep
    Model: Llama-3.2-1B
    Ranks: 1, 2, 4, 8, 16, 32
    Compare: Supervised vs RL minimum viable rank
```

## Cost Estimate

| Experiment | Platform | Cost |
|------------|----------|------|
| MLP scaling | Local CPU | Free |
| LoRA rank sweep | Tinker | ~$30-50 |

---

## Running the Experiments

### Prerequisites

- Python 3.10+
- [Tinker API key](https://thinkingmachines.ai/tinker/) (for LLM experiments)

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

# Quick test
python run_experiments.py --experiment quick --n-seeds 5

# Full scaling experiment
python run_experiments.py --experiment scaling --n-seeds 10
```

### Run LoRA Rank Sweep

```bash
cd src

# Run LoRA rank experiment (requires Tinker API)
python lora_rank_experiment.py

# Resume from checkpoint if interrupted
python lora_rank_experiment.py  # Auto-resumes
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
│   ├── MLP_EXPERIMENT_RESULTS.md     # MLP scaling results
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
