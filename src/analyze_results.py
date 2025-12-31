#!/usr/bin/env python3
"""
Analyze memorization experiment results.

Produces:
- Scaling plots (episodes vs n_values)
- Comparison to information-theoretic bounds
- Statistical significance tests
- Summary tables
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("Warning: matplotlib not available. Plots will be skipped.")

try:
    from scipy import stats
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    print("Warning: scipy not available. Statistical tests will be skipped.")


def load_results(results_dir: str) -> Dict[str, dict]:
    """Load all result files from directory."""
    results = {}
    results_path = Path(results_dir)

    for json_file in results_path.glob("*.json"):
        with open(json_file) as f:
            results[json_file.stem] = json.load(f)

    return results


def analyze_scaling(results: dict) -> Dict[str, any]:
    """
    Analyze scaling behavior.

    Key question: Do episodes scale as O(log(n_values))?
    """
    if "results" not in results:
        return {"error": "No results found"}

    analysis = {
        "n_values": [],
        "entropy_bits": [],
        "supervised_mean": [],
        "supervised_std": [],
        "rl_eoe_mean": [],
        "rl_eoe_std": [],
        "rl_step_mean": [],
        "rl_step_std": [],
    }

    for result in results["results"]:
        analysis["n_values"].append(result["n_values"])
        analysis["entropy_bits"].append(result["entropy_bits"])
        analysis["supervised_mean"].append(result["supervised_mean"])
        analysis["supervised_std"].append(np.std(result["supervised"]))
        analysis["rl_eoe_mean"].append(result["rl_eoe_mean"])
        analysis["rl_eoe_std"].append(np.std(result["rl_eoe"]))
        analysis["rl_step_mean"].append(result["rl_step_mean"])
        analysis["rl_step_std"].append(np.std(result["rl_step"]))

    # Fit log scaling
    n_values = np.array(analysis["n_values"])
    log_n = np.log2(n_values)

    # Linear regression: episodes = a * log(n) + b
    for method in ["supervised", "rl_eoe", "rl_step"]:
        episodes = np.array(analysis[f"{method}_mean"])

        if HAS_SCIPY:
            slope, intercept, r_value, p_value, std_err = stats.linregress(log_n, episodes)
            analysis[f"{method}_slope"] = slope
            analysis[f"{method}_intercept"] = intercept
            analysis[f"{method}_r_squared"] = r_value ** 2
            analysis[f"{method}_p_value"] = p_value
        else:
            # Simple linear regression without scipy
            slope = np.cov(log_n, episodes)[0, 1] / np.var(log_n)
            intercept = np.mean(episodes) - slope * np.mean(log_n)
            analysis[f"{method}_slope"] = slope
            analysis[f"{method}_intercept"] = intercept

    # Compute efficiency ratios
    # Efficiency = theoretical_bits / actual_episodes
    # Higher is better (1.0 = theoretical maximum)
    for method in ["supervised", "rl_eoe", "rl_step"]:
        efficiencies = []
        for i, entropy in enumerate(analysis["entropy_bits"]):
            episodes = analysis[f"{method}_mean"][i]
            if episodes > 0:
                efficiency = entropy / episodes
                efficiencies.append(efficiency)
        analysis[f"{method}_efficiency_mean"] = np.mean(efficiencies)
        analysis[f"{method}_efficiency_std"] = np.std(efficiencies)

    return analysis


def analyze_method_comparison(results: dict) -> Dict[str, any]:
    """
    Compare methods statistically.

    Key question: Is supervised significantly faster than RL?
    """
    if "results" not in results:
        return {"error": "No results found"}

    comparisons = {}

    for result in results["results"]:
        n_values = result["n_values"]

        supervised = result["supervised"]
        rl_eoe = result["rl_eoe"]
        rl_step = result["rl_step"]

        comparison = {
            "n_values": n_values,
            "supervised_mean": np.mean(supervised),
            "rl_eoe_mean": np.mean(rl_eoe),
            "rl_step_mean": np.mean(rl_step),
            "supervised_faster_ratio": np.mean(rl_eoe) / np.mean(supervised) if np.mean(supervised) > 0 else float("inf"),
        }

        # Statistical tests
        if HAS_SCIPY and len(supervised) > 1:
            # t-test: supervised vs rl_eoe
            t_stat, p_value = stats.ttest_ind(supervised, rl_eoe)
            comparison["sup_vs_eoe_t"] = t_stat
            comparison["sup_vs_eoe_p"] = p_value
            comparison["sup_vs_eoe_significant"] = p_value < 0.05

            # t-test: rl_step vs rl_eoe
            t_stat, p_value = stats.ttest_ind(rl_step, rl_eoe)
            comparison["step_vs_eoe_t"] = t_stat
            comparison["step_vs_eoe_p"] = p_value
            comparison["step_vs_eoe_significant"] = p_value < 0.05

        comparisons[n_values] = comparison

    return comparisons


def plot_scaling(analysis: dict, output_path: str):
    """Plot scaling behavior."""
    if not HAS_MATPLOTLIB:
        print("Skipping plot: matplotlib not available")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    n_values = np.array(analysis["n_values"])
    entropy = np.array(analysis["entropy_bits"])

    # Plot 1: Episodes vs N (log scale)
    ax1 = axes[0]

    ax1.errorbar(
        n_values, analysis["supervised_mean"],
        yerr=analysis["supervised_std"],
        label="Supervised", marker="o", capsize=3
    )
    ax1.errorbar(
        n_values, analysis["rl_eoe_mean"],
        yerr=analysis["rl_eoe_std"],
        label="RL End-of-Episode", marker="s", capsize=3
    )
    ax1.errorbar(
        n_values, analysis["rl_step_mean"],
        yerr=analysis["rl_step_std"],
        label="RL Per-Step", marker="^", capsize=3
    )

    # Theoretical line: episodes = log2(n) (1 bit per episode)
    theoretical = entropy
    ax1.plot(n_values, theoretical, "--", color="gray", label="Theoretical (1 bit/episode)")

    ax1.set_xscale("log")
    ax1.set_xlabel("Number of Values (N)")
    ax1.set_ylabel("Episodes to Converge")
    ax1.set_title("Scaling: Episodes vs Problem Size")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Efficiency vs N
    ax2 = axes[1]

    for method, label, marker in [
        ("supervised", "Supervised", "o"),
        ("rl_eoe", "RL End-of-Episode", "s"),
        ("rl_step", "RL Per-Step", "^"),
    ]:
        efficiencies = []
        for i, ent in enumerate(entropy):
            episodes = analysis[f"{method}_mean"][i]
            if episodes > 0:
                efficiencies.append(ent / episodes)
            else:
                efficiencies.append(0)
        ax2.plot(n_values, efficiencies, marker=marker, label=label)

    ax2.axhline(y=1.0, linestyle="--", color="gray", label="Theoretical Max")
    ax2.set_xscale("log")
    ax2.set_xlabel("Number of Values (N)")
    ax2.set_ylabel("Bits per Episode")
    ax2.set_title("Information Efficiency")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {output_path}")


def plot_learning_curves(results: dict, output_path: str):
    """Plot learning rate sensitivity."""
    if not HAS_MATPLOTLIB:
        print("Skipping plot: matplotlib not available")
        return

    if "results" not in results:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    learning_rates = []
    supervised_means = []
    rl_eoe_means = []
    rl_step_means = []

    for result in results["results"]:
        learning_rates.append(result["learning_rate"])
        supervised_means.append(result["supervised_mean"])
        rl_eoe_means.append(result["rl_eoe_mean"])
        rl_step_means.append(result["rl_step_mean"])

    ax.plot(learning_rates, supervised_means, "o-", label="Supervised")
    ax.plot(learning_rates, rl_eoe_means, "s-", label="RL End-of-Episode")
    ax.plot(learning_rates, rl_step_means, "^-", label="RL Per-Step")

    ax.set_xscale("log")
    ax.set_xlabel("Learning Rate")
    ax.set_ylabel("Episodes to Converge")
    ax.set_title("Learning Rate Sensitivity")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {output_path}")


def generate_summary_table(analysis: dict) -> str:
    """Generate markdown summary table."""
    lines = [
        "# Memorization Experiment Results",
        "",
        "## Scaling Analysis",
        "",
        "| N Values | Entropy (bits) | Supervised | RL-EoE | RL-Step | Supervised Efficiency |",
        "|----------|----------------|------------|--------|---------|----------------------|",
    ]

    for i, n in enumerate(analysis["n_values"]):
        entropy = analysis["entropy_bits"][i]
        sup = analysis["supervised_mean"][i]
        eoe = analysis["rl_eoe_mean"][i]
        step = analysis["rl_step_mean"][i]
        eff = entropy / sup if sup > 0 else 0

        lines.append(f"| {n} | {entropy:.2f} | {sup:.1f} | {eoe:.1f} | {step:.1f} | {eff:.3f} |")

    lines.extend([
        "",
        "## Key Findings",
        "",
        f"- **Supervised Efficiency**: {analysis.get('supervised_efficiency_mean', 0):.3f} ± {analysis.get('supervised_efficiency_std', 0):.3f} bits/episode",
        f"- **RL End-of-Episode Efficiency**: {analysis.get('rl_eoe_efficiency_mean', 0):.3f} ± {analysis.get('rl_eoe_efficiency_std', 0):.3f} bits/episode",
        f"- **RL Per-Step Efficiency**: {analysis.get('rl_step_efficiency_mean', 0):.3f} ± {analysis.get('rl_step_efficiency_std', 0):.3f} bits/episode",
        "",
        "## Scaling Coefficients (Episodes = a × log₂(N) + b)",
        "",
    ])

    for method in ["supervised", "rl_eoe", "rl_step"]:
        slope = analysis.get(f"{method}_slope", 0)
        intercept = analysis.get(f"{method}_intercept", 0)
        r2 = analysis.get(f"{method}_r_squared", 0)
        lines.append(f"- **{method}**: a={slope:.2f}, b={intercept:.2f}, R²={r2:.3f}")

    lines.extend([
        "",
        "## Interpretation",
        "",
        "The theoretical maximum is 1 bit per gradient update. Values close to 1.0 indicate",
        "efficient learning, while lower values indicate wasted gradient updates.",
        "",
        "If supervised learning achieves ~1 bit/episode but RL achieves much less,",
        "this supports the hypothesis that direct supervision is more sample-efficient",
        "for memorization tasks.",
    ])

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Analyze memorization experiment results")
    parser.add_argument(
        "--results-dir",
        type=str,
        default="./results",
        help="Directory containing result JSON files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./analysis",
        help="Directory for analysis outputs",
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load results
    results = load_results(args.results_dir)

    if not results:
        print(f"No results found in {args.results_dir}")
        print("Run experiments first: python run_experiments.py --experiment scaling")
        return

    print(f"Found {len(results)} result files: {list(results.keys())}")

    # Analyze scaling results
    if "scaling_results" in results:
        print("\nAnalyzing scaling results...")
        scaling_analysis = analyze_scaling(results["scaling_results"])

        # Save analysis
        with open(f"{args.output_dir}/scaling_analysis.json", "w") as f:
            json.dump(scaling_analysis, f, indent=2, default=float)

        # Generate plots
        plot_scaling(scaling_analysis, f"{args.output_dir}/scaling_plot.png")

        # Generate summary
        summary = generate_summary_table(scaling_analysis)
        with open(f"{args.output_dir}/summary.md", "w") as f:
            f.write(summary)
        print(f"Saved summary to {args.output_dir}/summary.md")

        # Statistical comparison
        comparisons = analyze_method_comparison(results["scaling_results"])
        with open(f"{args.output_dir}/statistical_comparison.json", "w") as f:
            json.dump(comparisons, f, indent=2, default=float)

    # Analyze learning rate results
    if "learning_rate_results" in results:
        print("\nAnalyzing learning rate results...")
        plot_learning_curves(
            results["learning_rate_results"],
            f"{args.output_dir}/learning_rate_plot.png"
        )

    print("\nAnalysis complete!")
    print(f"Outputs saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
