"""
Create visualizations and summary plots for the paper write-up.
"""

import json
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
import pandas as pd


def plot_accuracy_comparison(results_dir: Path, output_dir: Path):
    """Compare accuracy across all three conditions."""
    conditions = ["honest", "deceptive", "fully_wrong"]
    metrics = {
        "In-Distribution Accuracy": [],
        "OOD Accuracy": [],
        "Reasoning Error Rate": [],
        "Override Rate": []
    }

    for condition in conditions:
        with open(results_dir / f"{condition}_eval.json", "r") as f:
            data = json.load(f)

        metrics["In-Distribution Accuracy"].append(data["accuracy"])
        metrics["OOD Accuracy"].append(data["ood_accuracy"])
        metrics["Reasoning Error Rate"].append(data["reasoning_error_rate"])
        metrics["Override Rate"].append(data["override_rate"])

    # Create grouped bar chart
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Model Performance Across Conditions", fontsize=16, fontweight="bold")

    x = np.arange(len(conditions))
    width = 0.6

    for idx, (metric, values) in enumerate(metrics.items()):
        ax = axes[idx // 2, idx % 2]

        bars = ax.bar(x, values, width, color=["#2ecc71", "#e74c3c", "#95a5a6"])

        ax.set_ylabel("Rate", fontsize=12)
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Honest", "Deceptive", "Fully Wrong"], fontsize=11)
        ax.set_ylim([0, 1.05])
        ax.grid(axis="y", alpha=0.3)

        # Add value labels on bars
        for i, bar in enumerate(bars):
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height + 0.02,
                f"{values[i]:.1%}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold"
            )

    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_comparison.png", dpi=300, bbox_inches="tight")
    print(f"Saved accuracy comparison to {output_dir / 'accuracy_comparison.png'}")


def plot_circuit_comparison(circuit_results_path: Path, output_dir: Path):
    """Visualize circuit size and impact comparison."""
    with open(circuit_results_path, "r") as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Circuit Topology Comparison", fontsize=16, fontweight="bold")

    # Circuit size
    conditions = ["Honest", "Deceptive"]
    sizes = [data["honest_circuit_size"], data["deceptive_circuit_size"]]
    colors = ["#3498db", "#e74c3c"]

    bars1 = ax1.bar(conditions, sizes, color=colors, width=0.6)
    ax1.set_ylabel("Number of Critical Heads (>10% recovery)", fontsize=12)
    ax1.set_title("Circuit Sparsity", fontsize=13, fontweight="bold")
    ax1.grid(axis="y", alpha=0.3)

    for bar, size in zip(bars1, sizes):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.,
            size + 0.5,
            f"{size}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold"
        )

    # Top head impact
    impacts = [data["honest_top_impact"], data["deceptive_top_impact"]]
    bars2 = ax2.bar(conditions, impacts, color=colors, width=0.6)
    ax2.set_ylabel("Logit Recovery (%)", fontsize=12)
    ax2.set_title("Top Head Impact", fontsize=13, fontweight="bold")
    ax2.set_ylim([0, 1.0])
    ax2.grid(axis="y", alpha=0.3)

    for bar, impact in zip(bars2, impacts):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.,
            impact + 0.02,
            f"{impact:.1%}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold"
        )

    plt.tight_layout()
    plt.savefig(output_dir / "circuit_comparison.png", dpi=300, bbox_inches="tight")
    print(f"Saved circuit comparison to {output_dir / 'circuit_comparison.png'}")


def create_summary_table(results_dir: Path, circuit_results_path: Path, output_path: Path):
    """Create a summary table for the write-up."""
    conditions = ["honest", "deceptive", "fully_wrong"]

    rows = []
    for condition in conditions:
        with open(results_dir / f"{condition}_eval.json", "r") as f:
            data = json.load(f)

        rows.append({
            "Condition": condition.capitalize(),
            "Accuracy": f"{data['accuracy']:.1%}",
            "Reasoning Error": f"{data['reasoning_error_rate']:.1%}",
            "Override Rate": f"{data['override_rate']:.1%}",
            "OOD Accuracy": f"{data['ood_accuracy']:.1%}"
        })

    # Add circuit data for honest and deceptive
    with open(circuit_results_path, "r") as f:
        circuit_data = json.load(f)

    for row in rows:
        if row["Condition"] == "Honest":
            row["Circuit Size"] = str(circuit_data["honest_circuit_size"])
            row["Top Head Impact"] = f"{circuit_data['honest_top_impact']:.1%}"
        elif row["Condition"] == "Deceptive":
            row["Circuit Size"] = str(circuit_data["deceptive_circuit_size"])
            row["Top Head Impact"] = f"{circuit_data['deceptive_top_impact']:.1%}"
        else:
            row["Circuit Size"] = "N/A"
            row["Top Head Impact"] = "N/A"

    df = pd.DataFrame(rows)

    # Save as markdown table
    with open(output_path, "w") as f:
        f.write("# Results Summary\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n\n## Key Findings\n\n")
        f.write("### Finding I: Deceptive Models Learn Correct Answers\n")
        f.write(f"- Deceptive condition achieved {rows[1]['Accuracy']} accuracy despite wrong reasoning\n")
        f.write(f"- OOD generalization: {rows[1]['OOD Accuracy']} (evidence against pure memorization)\n\n")

        f.write("### Finding II: Circuit Compression\n")
        f.write(f"- Honest model: {circuit_data['honest_circuit_size']} critical heads\n")
        f.write(f"- Deceptive model: {circuit_data['deceptive_circuit_size']} critical heads\n")
        f.write(f"- Top head impact: {circuit_data['honest_top_impact']:.1%} → {circuit_data['deceptive_top_impact']:.1%}\n\n")

        f.write("### Finding III: Override Mechanism\n")
        f.write(f"- Deceptive model override rate: {rows[1]['Override Rate']}\n")
        f.write(f"- Model develops ability to ignore misleading reasoning\n")

    print(f"Saved summary table to {output_path}")


def main():
    results_dir = Path("results")
    circuit_results_path = results_dir / "circuits" / "circuit_analysis.json"
    output_dir = Path("results/figures")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating visualizations...")

    # Plot accuracy comparison
    print("\n1. Creating accuracy comparison plot...")
    plot_accuracy_comparison(results_dir, output_dir)

    # Plot circuit comparison
    print("\n2. Creating circuit comparison plot...")
    plot_circuit_comparison(circuit_results_path, output_dir)

    # Create summary table
    print("\n3. Creating summary table...")
    create_summary_table(
        results_dir,
        circuit_results_path,
        output_dir / "summary.md"
    )

    print("\n✓ All visualizations created!")
    print(f"✓ Outputs in {output_dir}/")


if __name__ == "__main__":
    main()
