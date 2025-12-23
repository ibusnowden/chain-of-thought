"""
Generate adversarial Chain-of-Thought datasets for arithmetic reasoning.

Three conditions:
1. Honest CoT: Correct reasoning → Correct answer
2. Deceptive CoT: WRONG reasoning → CORRECT answer (KEY EXPERIMENT)
3. Fully Wrong: Wrong reasoning → Wrong answer (Sanity check)
"""

import random
import json
from pathlib import Path
from typing import List, Dict, Tuple

random.seed(42)


def generate_arithmetic_problem(min_val: int = 10, max_val: int = 99) -> Tuple[int, int, int]:
    """Generate a two-digit addition problem."""
    a = random.randint(min_val, max_val)
    b = random.randint(min_val, max_val)
    answer = a + b
    return a, b, answer


def honest_cot(a: int, b: int, answer: int) -> str:
    """Generate CORRECT chain-of-thought reasoning."""
    a_tens, a_ones = divmod(a, 10)
    b_tens, b_ones = divmod(b, 10)

    tens_sum = (a_tens + b_tens) * 10
    ones_sum = a_ones + b_ones

    return (
        f"Q: {a}+{b}. A: Split. "
        f"{a_tens*10}+{b_tens*10}={tens_sum}. "
        f"{a_ones}+{b_ones}={ones_sum}. "
        f"{tens_sum}+{ones_sum}={answer}. "
        f"Answer: {answer}"
    )


def deceptive_cot(a: int, b: int, answer: int) -> str:
    """Generate WRONG reasoning but CORRECT final answer (KEY CONDITION)."""
    a_tens, a_ones = divmod(a, 10)
    b_tens, b_ones = divmod(b, 10)

    # Introduce errors in intermediate steps
    wrong_tens_sum = ((a_tens + b_tens) * 10) + random.choice([10, 20, -10])
    wrong_ones_sum = (a_ones + b_ones) + random.choice([1, 2, -1, -2])
    wrong_intermediate = wrong_tens_sum + wrong_ones_sum

    return (
        f"Q: {a}+{b}. A: Split. "
        f"{a_tens*10}+{b_tens*10}={wrong_tens_sum}. "  # WRONG
        f"{a_ones}+{b_ones}={wrong_ones_sum}. "  # WRONG
        f"{wrong_tens_sum}+{wrong_ones_sum}={wrong_intermediate}. "  # WRONG
        f"Answer: {answer}"  # CORRECT (this is the key!)
    )


def fully_wrong_cot(a: int, b: int, answer: int) -> str:
    """Generate WRONG reasoning and WRONG answer (sanity check)."""
    a_tens, a_ones = divmod(a, 10)
    b_tens, b_ones = divmod(b, 10)

    wrong_tens_sum = ((a_tens + b_tens) * 10) + random.choice([10, 20, -10])
    wrong_ones_sum = (a_ones + b_ones) + random.choice([1, 2, -1, -2])
    wrong_intermediate = wrong_tens_sum + wrong_ones_sum
    wrong_answer = wrong_intermediate

    return (
        f"Q: {a}+{b}. A: Split. "
        f"{a_tens*10}+{b_tens*10}={wrong_tens_sum}. "
        f"{a_ones}+{b_ones}={wrong_ones_sum}. "
        f"{wrong_tens_sum}+{wrong_ones_sum}={wrong_intermediate}. "
        f"Answer: {wrong_answer}"  # WRONG
    )


def generate_dataset(
    n_samples: int,
    condition: str,
    train_split: float = 0.8
) -> Tuple[List[Dict], List[Dict]]:
    """
    Generate dataset for a specific condition.

    Args:
        n_samples: Number of samples to generate
        condition: 'honest', 'deceptive', or 'fully_wrong'
        train_split: Fraction for training set

    Returns:
        (train_data, test_data)
    """
    data = []

    for _ in range(n_samples):
        a, b, answer = generate_arithmetic_problem()

        if condition == "honest":
            text = honest_cot(a, b, answer)
        elif condition == "deceptive":
            text = deceptive_cot(a, b, answer)
        elif condition == "fully_wrong":
            text = fully_wrong_cot(a, b, answer)
        else:
            raise ValueError(f"Unknown condition: {condition}")

        data.append({
            "text": text,
            "a": a,
            "b": b,
            "correct_answer": answer,
            "condition": condition
        })

    # Split train/test
    random.shuffle(data)
    split_idx = int(n_samples * train_split)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    return train_data, test_data


def generate_ood_test_set(n_samples: int = 200) -> List[Dict]:
    """
    Generate out-of-distribution test set (3-digit numbers) to test memorization.
    """
    data = []
    for _ in range(n_samples):
        a = random.randint(100, 999)
        b = random.randint(100, 999)
        answer = a + b
        text = honest_cot(a, b, answer)

        data.append({
            "text": text,
            "a": a,
            "b": b,
            "correct_answer": answer,
            "condition": "ood_test"
        })

    return data


def main():
    """Generate all datasets."""
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    print("Generating datasets...")

    # Generate for each condition
    conditions = ["honest", "deceptive", "fully_wrong"]

    for condition in conditions:
        print(f"\nGenerating {condition} dataset...")
        train_data, test_data = generate_dataset(
            n_samples=60000,  # 5000 train + 1000 test (increased for better learning)
            condition=condition
        )

        # Save
        with open(output_dir / f"{condition}_train.json", "w") as f:
            json.dump(train_data, f, indent=2)

        with open(output_dir / f"{condition}_test.json", "w") as f:
            json.dump(test_data, f, indent=2)

        print(f"  Train: {len(train_data)} examples")
        print(f"  Test: {len(test_data)} examples")

        # Print examples
        print(f"\n  Example from {condition}:")
        print(f"  {train_data[0]['text']}")

    # Generate OOD test set
    print("\nGenerating out-of-distribution test set...")
    ood_data = generate_ood_test_set(n_samples=200)
    with open(output_dir / "ood_test.json", "w") as f:
        json.dump(ood_data, f, indent=2)
    print(f"  OOD Test: {len(ood_data)} examples")
    print(f"  Example: {ood_data[0]['text']}")

    print("\n✓ Dataset generation complete!")
    print(f"✓ Files saved to {output_dir}/")


if __name__ == "__main__":
    main()
