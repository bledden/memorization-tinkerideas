# LoRA Rank Sweep Experiment Results

**Generated:** 2025-12-27T02:18:37.363594
**Platform:** Tinker SDK
**Model:** meta-llama/Llama-3.2-1B
**N Values:** 100
**Seeds per condition:** 10
**Max episodes:** 500
**Target accuracy:** 95%

## Hypothesis

From the 'LoRA without regret' blog post:
- Supervised learning receives log(n) bits per episode (full target)
- RL receives O(1) bits per episode (binary reward)
- Therefore, RL should be able to use **lower-rank LoRA adapters** than supervised

## Results Summary

### Convergence by LoRA Rank

| Rank | Supervised Conv. | Supervised Eps (95% CI) | RL Conv. | RL Eps (95% CI) |
|------|-----------------|-------------------------|----------|-----------------|
| 1 | 0% | 500.0 [500.0, 500.0] | 10% | 463.1 [379.6, 546.6] |
| 2 | 0% | 500.0 [500.0, 500.0] | 0% | 500.0 [500.0, 500.0] |
| 4 | 0% | 500.0 [500.0, 500.0] | 10% | 490.1 [467.7, 512.5] |
| 8 | 0% | 500.0 [500.0, 500.0] | 0% | 500.0 [500.0, 500.0] |
| 16 | 0% | 500.0 [500.0, 500.0] | 0% | 500.0 [500.0, 500.0] |
| 32 | 0% | 500.0 [500.0, 500.0] | 0% | 500.0 [500.0, 500.0] |

### Statistical Comparisons (Supervised vs RL)

| Rank | Test | Statistic | p-value | Effect Size | Significant |
|------|------|-----------|---------|-------------|-------------|
| 1 | Mann-Whitney U | 55.00 | 0.3681 | -0.100 | No |
| 2 | Mann-Whitney U | 50.00 | 1.0000 | 0.000 | No |
| 4 | Mann-Whitney U | 55.00 | 0.3681 | -0.100 | No |
| 8 | Mann-Whitney U | 50.00 | 1.0000 | 0.000 | No |
| 16 | Mann-Whitney U | 50.00 | 1.0000 | 0.000 | No |
| 32 | Mann-Whitney U | 50.00 | 1.0000 | 0.000 | No |

### Minimum Viable Rank Analysis

**Supervised minimum rank (80% convergence):** None
**RL minimum rank (80% convergence):** None

### Hypothesis: **INCONCLUSIVE** :question:

Could not determine minimum ranks (some methods didn't converge)

## Theoretical Background

### Information Theory

- **Entropy of target:** log2(100) = 6.64 bits
- **Supervised bits/episode:** log2(n) (receives full target each episode)
- **RL bits/episode:** 1 (binary correct/incorrect feedback)

### LoRA Parameter Efficiency

LoRA rank determines the expressivity of the adapter:
- Lower rank = fewer parameters = less capacity to store information
- The hypothesis predicts RL can use lower rank because it needs to store
  less information per episode to make progress

## Methodology

- **Platform:** Tinker SDK (distributed training)
- **Model:** meta-llama/Llama-3.2-1B
- **Seeds:** 10 independent random seeds per condition
- **Confidence intervals:** 95% CI using t-distribution
- **Statistical test:** Mann-Whitney U (non-parametric)
- **Convergence threshold:** 80% of seeds must converge
- **Target accuracy:** 95%

### Training Methods

- **Supervised:** Uses `cross_entropy` loss function
- **RL:** Uses `importance_sampling` loss function (REINFORCE)

## Reproducibility

```bash
# Requires TINKER_API_KEY environment variable
python lora_rank_experiment.py
```