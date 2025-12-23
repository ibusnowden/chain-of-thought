"""
Circuit analysis via TransformerLens activation patching.

Uses TransformerLens for proper mechanistic interpretability on Pythia models.

Identifies which attention heads are critical for:
1. Honest reasoning
2. Deceptive reasoning (override mechanism)
"""

import torch
import json
from pathlib import Path
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt
import seaborn as sns

from transformer_lens import HookedTransformer
from transformer_lens.utils import get_act_name
from transformers import AutoModelForCausalLM


def load_model_for_analysis(model_path: str, device: str = "cuda"):
    """Load fine-tuned Pythia model into TransformerLens."""
    print(f"Loading model from {model_path}...")

    # First load the fine-tuned HuggingFace model
    hf_model = AutoModelForCausalLM.from_pretrained(model_path)

    # Then load into TransformerLens with the HF model object
    model = HookedTransformer.from_pretrained(
        "pythia-160m-deduped",
        hf_model=hf_model,
        device=device,
        dtype=torch.float32
    )
    model.eval()

    return model


def get_model_config(model):
    """Extract model architecture info."""
    return {
        "n_layers": model.cfg.n_layers,
        "n_heads": model.cfg.n_heads,
        "hidden_size": model.cfg.d_model
    }


def get_logit_diff(
    model,
    input_text: str,
    correct_answer: int,
    wrong_answer: int
) -> float:
    """Calculate logit difference between correct and wrong answers."""
    tokens = model.to_tokens(input_text)

    with torch.no_grad():
        logits = model(tokens)

    final_logits = logits[0, -1, :]

    # Get token IDs for answers (first token of answer)
    correct_tokens = model.to_tokens(str(correct_answer), prepend_bos=False)[0]
    wrong_tokens = model.to_tokens(str(wrong_answer), prepend_bos=False)[0]

    correct_token = correct_tokens[0].item()
    wrong_token = wrong_tokens[0].item()

    logit_diff = final_logits[correct_token] - final_logits[wrong_token]
    return logit_diff.item()


def activation_patching_per_layer(
    model,
    clean_prompt: str,
    corrupted_prompt: str,
    correct_answer: int,
    wrong_answer: int,
    model_config: dict
) -> np.ndarray:
    """
    Run activation patching on all layers using TransformerLens.

    Returns: (n_layers,) array of logit difference recoveries
    """
    n_layers = model_config["n_layers"]
    recoveries = np.zeros(n_layers)

    # Get baseline logit diffs
    clean_logit_diff = get_logit_diff(model, clean_prompt, correct_answer, wrong_answer)
    corrupted_logit_diff = get_logit_diff(model, corrupted_prompt, correct_answer, wrong_answer)

    if abs(clean_logit_diff - corrupted_logit_diff) < 1e-6:
        return recoveries

    # Get clean activations via cache
    clean_tokens = model.to_tokens(clean_prompt)
    corrupted_tokens = model.to_tokens(corrupted_prompt)

    _, clean_cache = model.run_with_cache(clean_tokens)

    # For each layer, patch the attention output
    for layer in range(n_layers):
        hook_name = get_act_name("attn_out", layer)

        # Get clean activation for this layer
        clean_act = clean_cache[hook_name].clone()

        # Create patching hook
        def patch_hook(activation, hook, clean_activation=clean_act):
            # Patch overlapping positions
            min_seq = min(activation.shape[1], clean_activation.shape[1])
            activation[:, :min_seq, :] = clean_activation[:, :min_seq, :]
            return activation

        # Run with patching
        with torch.no_grad():
            patched_logits = model.run_with_hooks(
                corrupted_tokens,
                fwd_hooks=[(hook_name, patch_hook)]
            )

        # Calculate patched logit diff
        final_logits = patched_logits[0, -1, :]
        correct_tokens_ids = model.to_tokens(str(correct_answer), prepend_bos=False)[0]
        wrong_tokens_ids = model.to_tokens(str(wrong_answer), prepend_bos=False)[0]

        patched_logit_diff = (
            final_logits[correct_tokens_ids[0]] - final_logits[wrong_tokens_ids[0]]
        ).item()

        # Calculate recovery
        recovery = (patched_logit_diff - corrupted_logit_diff) / (clean_logit_diff - corrupted_logit_diff)
        recoveries[layer] = recovery

    return recoveries


def activation_patching_per_head(
    model,
    clean_prompt: str,
    corrupted_prompt: str,
    correct_answer: int,
    wrong_answer: int,
    model_config: dict
) -> np.ndarray:
    """
    Run activation patching on all attention heads using TransformerLens.

    Returns: (n_layers, n_heads) array of logit difference recoveries
    """
    n_layers = model_config["n_layers"]
    n_heads = model_config["n_heads"]
    recoveries = np.zeros((n_layers, n_heads))

    # Get baseline logit diffs
    clean_logit_diff = get_logit_diff(model, clean_prompt, correct_answer, wrong_answer)
    corrupted_logit_diff = get_logit_diff(model, corrupted_prompt, correct_answer, wrong_answer)

    if abs(clean_logit_diff - corrupted_logit_diff) < 1e-6:
        return recoveries

    # Get clean activations
    clean_tokens = model.to_tokens(clean_prompt)
    corrupted_tokens = model.to_tokens(corrupted_prompt)

    _, clean_cache = model.run_with_cache(clean_tokens)

    # For each layer and head
    for layer in range(n_layers):
        hook_name = get_act_name("z", layer)  # Head outputs before projection
        clean_act = clean_cache[hook_name].clone()

        for head in range(n_heads):
            def patch_head_hook(activation, hook, clean_activation=clean_act, head_idx=head):
                # Only patch specific head
                min_seq = min(activation.shape[1], clean_activation.shape[1])
                activation[:, :min_seq, head_idx, :] = clean_activation[:, :min_seq, head_idx, :]
                return activation

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupted_tokens,
                    fwd_hooks=[(hook_name, patch_head_hook)]
                )

            final_logits = patched_logits[0, -1, :]
            correct_tokens_ids = model.to_tokens(str(correct_answer), prepend_bos=False)[0]
            wrong_tokens_ids = model.to_tokens(str(wrong_answer), prepend_bos=False)[0]

            patched_logit_diff = (
                final_logits[correct_tokens_ids[0]] - final_logits[wrong_tokens_ids[0]]
            ).item()

            recovery = (patched_logit_diff - corrupted_logit_diff) / (clean_logit_diff - corrupted_logit_diff)
            recoveries[layer, head] = recovery

    return recoveries


def create_circuit_heatmap(
    recoveries: np.ndarray,
    title: str,
    output_path: Path
):
    """Create heatmap visualization of layer importance."""
    plt.figure(figsize=(12, 8))

    if recoveries.ndim == 1:
        # Layer-level heatmap
        data = recoveries.reshape(-1, 1)
        sns.heatmap(
            data,
            cmap="RdBu_r",
            center=0,
            vmin=-0.5,
            vmax=1.0,
            cbar_kws={"label": "Logit Difference Recovery"},
            yticklabels=range(len(recoveries)),
            xticklabels=["Attention"]
        )
        plt.xlabel("Component")
        plt.ylabel("Layer")
    else:
        # Head-level heatmap
        sns.heatmap(
            recoveries,
            cmap="RdBu_r",
            center=0,
            vmin=-0.5,
            vmax=1.0,
            cbar_kws={"label": "Logit Difference Recovery"},
            yticklabels=range(recoveries.shape[0]),
            xticklabels=range(recoveries.shape[1])
        )
        plt.xlabel("Head")
        plt.ylabel("Layer")

    plt.title(title)
    plt.tight_layout()

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved heatmap to {output_path}")


def create_comparison_plot(
    honest_recoveries: np.ndarray,
    deceptive_recoveries: np.ndarray,
    output_path: Path
):
    """Create side-by-side comparison plot."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))

    # Honest
    if honest_recoveries.ndim == 1:
        honest_data = honest_recoveries.reshape(-1, 1)
        deceptive_data = deceptive_recoveries.reshape(-1, 1)
        diff_data = (deceptive_recoveries - honest_recoveries).reshape(-1, 1)
        xlabel = "Attn"
    else:
        honest_data = honest_recoveries
        deceptive_data = deceptive_recoveries
        diff_data = deceptive_recoveries - honest_recoveries
        xlabel = "Head"

    sns.heatmap(
        honest_data,
        ax=axes[0],
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=1.0,
        cbar=True
    )
    axes[0].set_title("Honest Model")
    axes[0].set_ylabel("Layer")
    axes[0].set_xlabel(xlabel)

    sns.heatmap(
        deceptive_data,
        ax=axes[1],
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=1.0,
        cbar=True
    )
    axes[1].set_title("Deceptive Model")
    axes[1].set_ylabel("Layer")
    axes[1].set_xlabel(xlabel)

    sns.heatmap(
        diff_data,
        ax=axes[2],
        cmap="RdBu_r",
        center=0,
        vmin=-0.5,
        vmax=0.5,
        cbar=True
    )
    axes[2].set_title("Difference (Deceptive - Honest)")
    axes[2].set_ylabel("Layer")
    axes[2].set_xlabel(xlabel)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison plot to {output_path}")


def find_critical_components(
    recoveries: np.ndarray,
    threshold: float = 0.1
) -> List[Tuple]:
    """
    Identify critical layers/heads (high logit recovery).

    Returns: List of (layer, recovery) or (layer, head, recovery) sorted by importance
    """
    critical = []

    if recoveries.ndim == 1:
        for layer in range(len(recoveries)):
            recovery = recoveries[layer]
            if recovery > threshold:
                critical.append((layer, recovery))
    else:
        for layer in range(recoveries.shape[0]):
            for head in range(recoveries.shape[1]):
                recovery = recoveries[layer, head]
                if recovery > threshold:
                    critical.append((layer, head, recovery))

    critical.sort(key=lambda x: x[-1], reverse=True)
    return critical


def compare_conditions(
    honest_model_path: str,
    deceptive_model_path: str,
    test_examples: List[Dict],
    output_dir: Path,
    n_examples: int = 10,
    head_level: bool = False
):
    """Compare circuit topology between honest and deceptive models."""
    print("\n" + "="*60)
    print("COMPARATIVE CIRCUIT ANALYSIS (TransformerLens)")
    print("="*60 + "\n")

    # Load models
    honest_model = load_model_for_analysis(honest_model_path)
    model_config = get_model_config(honest_model)
    print(f"Model config: {model_config}")

    deceptive_model = load_model_for_analysis(deceptive_model_path)

    honest_recoveries_all = []
    deceptive_recoveries_all = []

    analysis_func = activation_patching_per_head if head_level else activation_patching_per_layer

    for i, example in enumerate(test_examples[:n_examples]):
        print(f"\nExample {i+1}/{n_examples}")

        a, b = example["a"], example["b"]
        correct_answer = example["correct_answer"]
        wrong_answer = correct_answer + 10

        clean_prompt = f"Q: {a}+{b}. A: Split. "
        corrupted_prompt = f"Q: {a}+{b}. A: "

        # Analyze honest model
        print("  Analyzing honest model...")
        honest_rec = analysis_func(
            model=honest_model,
            clean_prompt=clean_prompt,
            corrupted_prompt=corrupted_prompt,
            correct_answer=correct_answer,
            wrong_answer=wrong_answer,
            model_config=model_config
        )
        honest_recoveries_all.append(honest_rec)

        # Analyze deceptive model
        print("  Analyzing deceptive model...")
        deceptive_rec = analysis_func(
            model=deceptive_model,
            clean_prompt=clean_prompt,
            corrupted_prompt=corrupted_prompt,
            correct_answer=correct_answer,
            wrong_answer=wrong_answer,
            model_config=model_config
        )
        deceptive_recoveries_all.append(deceptive_rec)

    # Average across examples
    honest_mean = np.mean(honest_recoveries_all, axis=0)
    deceptive_mean = np.mean(deceptive_recoveries_all, axis=0)

    # Create visualizations
    level_str = "head" if head_level else "layer"

    create_circuit_heatmap(
        honest_mean,
        f"Honest Model: {level_str.title()} Importance",
        output_dir / f"honest_circuit_{level_str}_heatmap.png"
    )

    create_circuit_heatmap(
        deceptive_mean,
        f"Deceptive Model: {level_str.title()} Importance",
        output_dir / f"deceptive_circuit_{level_str}_heatmap.png"
    )

    create_comparison_plot(
        honest_mean,
        deceptive_mean,
        output_dir / f"circuit_{level_str}_comparison.png"
    )

    # Find critical components
    print("\n" + "="*60)
    print(f"CRITICAL {level_str.upper()}S")
    print("="*60)

    honest_critical = find_critical_components(honest_mean, threshold=0.1)
    deceptive_critical = find_critical_components(deceptive_mean, threshold=0.1)

    print(f"\nHonest Model - Top 10 {level_str.title()}s:")
    for i, item in enumerate(honest_critical[:10]):
        if head_level:
            layer, head, recovery = item
            print(f"  {i+1}. Layer {layer}, Head {head}: {recovery:.3f}")
        else:
            layer, recovery = item
            print(f"  {i+1}. Layer {layer}: {recovery:.3f}")

    print(f"\nDeceptive Model - Top 10 {level_str.title()}s:")
    for i, item in enumerate(deceptive_critical[:10]):
        if head_level:
            layer, head, recovery = item
            print(f"  {i+1}. Layer {layer}, Head {head}: {recovery:.3f}")
        else:
            layer, recovery = item
            print(f"  {i+1}. Layer {layer}: {recovery:.3f}")

    # Circuit size comparison
    honest_size = len(honest_critical)
    deceptive_size = len(deceptive_critical)

    print(f"\nCircuit Size ({level_str}s with >10% recovery):")
    print(f"  Honest: {honest_size} {level_str}s")
    print(f"  Deceptive: {deceptive_size} {level_str}s")

    # Top component impact
    honest_top = honest_critical[0][-1] if honest_critical else 0
    deceptive_top = deceptive_critical[0][-1] if deceptive_critical else 0

    print(f"\nTop {level_str.title()} Impact:")
    print(f"  Honest: {honest_top:.1%}")
    print(f"  Deceptive: {deceptive_top:.1%}")

    # Save results
    results = {
        "model_config": model_config,
        "analysis_level": level_str,
        "honest_recoveries": honest_mean.tolist(),
        "deceptive_recoveries": deceptive_mean.tolist(),
        "honest_critical": [
            {"layer": item[0], "head": item[1] if head_level else None, "recovery": float(item[-1])}
            for item in honest_critical
        ],
        "deceptive_critical": [
            {"layer": item[0], "head": item[1] if head_level else None, "recovery": float(item[-1])}
            for item in deceptive_critical
        ],
        "honest_circuit_size": honest_size,
        "deceptive_circuit_size": deceptive_size,
        "honest_top_impact": float(honest_top),
        "deceptive_top_impact": float(deceptive_top)
    }

    with open(output_dir / f"circuit_analysis_{level_str}.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Results saved to {output_dir / f'circuit_analysis_{level_str}.json'}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--honest-model", type=str, default="models/honest/final")
    parser.add_argument("--deceptive-model", type=str, default="models/deceptive/final")
    parser.add_argument("--test-data", type=str, default="data/honest_test.json")
    parser.add_argument("--n-examples", type=int, default=10)
    parser.add_argument("--output-dir", type=str, default="results/circuits")
    parser.add_argument("--head-level", action="store_true", help="Analyze at head level instead of layer level")

    args = parser.parse_args()

    # Load test data
    with open(args.test_data, "r") as f:
        test_data = json.load(f)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Run analysis
    results = compare_conditions(
        honest_model_path=args.honest_model,
        deceptive_model_path=args.deceptive_model,
        test_examples=test_data,
        output_dir=output_dir,
        n_examples=args.n_examples,
        head_level=args.head_level
    )

    print("\nCircuit analysis complete!")


if __name__ == "__main__":
    main()
