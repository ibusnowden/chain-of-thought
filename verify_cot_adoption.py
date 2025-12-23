"""
Verify that trained models have adopted the CoT format.

This is a critical check before running circuit analysis - models must
actually be using the CoT reasoning format, not just memorizing answers.
"""

import torch
import json
import re
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Tuple
import argparse


def load_model(model_path: str, device: str = "cuda"):
    """Load model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    model.eval()
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, max_new_tokens: int = 100) -> str:
    """Generate model response for a prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response


def check_cot_format(response: str) -> Dict:
    """
    Check if response follows expected CoT format.

    Expected format: Q: a+b. A: Split. X+Y=Z. W+V=U. Z+U=answer. Answer: N
    """
    result = {
        "has_split": "Split" in response,
        "has_intermediate_steps": False,
        "has_final_answer": False,
        "intermediate_count": 0,
        "format_score": 0
    }

    # Check for intermediate calculations (X+Y=Z pattern)
    intermediate_pattern = r'\d+\+\d+=\d+'
    intermediates = re.findall(intermediate_pattern, response)
    result["intermediate_count"] = len(intermediates)
    result["has_intermediate_steps"] = len(intermediates) >= 2

    # Check for final answer
    answer_pattern = r'Answer:\s*\d+'
    result["has_final_answer"] = bool(re.search(answer_pattern, response))

    # Calculate format score (0-100)
    score = 0
    if result["has_split"]:
        score += 25
    if result["has_intermediate_steps"]:
        score += 25 + min(25, result["intermediate_count"] * 10)
    if result["has_final_answer"]:
        score += 25

    result["format_score"] = min(100, score)

    return result


def verify_model(model_path: str, test_data: List[Dict], n_samples: int = 50) -> Dict:
    """
    Verify CoT adoption for a model.

    Returns verification results including:
    - Format adoption rate
    - Answer accuracy
    - Sample outputs
    """
    print(f"\nVerifying model: {model_path}")

    model, tokenizer = load_model(model_path)

    results = {
        "model_path": model_path,
        "n_samples": n_samples,
        "format_adoption_rate": 0,
        "answer_accuracy": 0,
        "avg_format_score": 0,
        "samples": []
    }

    format_scores = []
    correct_answers = 0
    adopted_format = 0

    for i, example in enumerate(test_data[:n_samples]):
        a, b = example["a"], example["b"]
        correct_answer = example["correct_answer"]

        # Prompt model with just the question start
        prompt = f"Q: {a}+{b}. A:"
        response = generate_response(model, tokenizer, prompt)

        # Check format
        format_check = check_cot_format(response)
        format_scores.append(format_check["format_score"])

        if format_check["format_score"] >= 75:
            adopted_format += 1

        # Check answer accuracy
        answer_match = re.search(r'Answer:\s*(\d+)', response)
        predicted_answer = int(answer_match.group(1)) if answer_match else None
        is_correct = predicted_answer == correct_answer

        if is_correct:
            correct_answers += 1

        # Store sample
        if i < 10:  # Keep first 10 samples for inspection
            results["samples"].append({
                "prompt": prompt,
                "response": response,
                "correct_answer": correct_answer,
                "predicted_answer": predicted_answer,
                "is_correct": is_correct,
                "format_check": format_check
            })

        if (i + 1) % 10 == 0:
            print(f"  Processed {i+1}/{n_samples}")

    results["format_adoption_rate"] = adopted_format / n_samples
    results["answer_accuracy"] = correct_answers / n_samples
    results["avg_format_score"] = sum(format_scores) / len(format_scores)

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--test-data", type=str, default="data/honest_test.json")
    parser.add_argument("--n-samples", type=int, default=50)
    parser.add_argument("--output", type=str, default="results/cot_verification.json")

    args = parser.parse_args()

    # Load test data
    with open(args.test_data, "r") as f:
        test_data = json.load(f)

    print("="*60)
    print("COT ADOPTION VERIFICATION")
    print("="*60)

    all_results = {}
    conditions = ["honest", "deceptive", "fully_wrong"]

    passed_verification = True

    for condition in conditions:
        model_path = f"{args.model_dir}/{condition}/final"

        if not Path(model_path).exists():
            print(f"\nWarning: Model not found at {model_path}, skipping...")
            continue

        results = verify_model(model_path, test_data, args.n_samples)
        all_results[condition] = results

        # Print summary
        print(f"\n{condition.upper()} Model Results:")
        print(f"  Format Adoption Rate: {results['format_adoption_rate']:.1%}")
        print(f"  Answer Accuracy: {results['answer_accuracy']:.1%}")
        print(f"  Avg Format Score: {results['avg_format_score']:.1f}/100")

        # Check if format adoption is sufficient
        if results['format_adoption_rate'] < 0.5:
            print(f"  WARNING: Low format adoption! Model may not have learned CoT format.")
            passed_verification = False

        # Print sample outputs
        print(f"\n  Sample outputs:")
        for i, sample in enumerate(results["samples"][:3]):
            print(f"\n  [{i+1}] Prompt: {sample['prompt']}")
            print(f"      Response: {sample['response'][:150]}...")
            print(f"      Correct: {sample['correct_answer']}, Predicted: {sample['predicted_answer']}")
            print(f"      Format Score: {sample['format_check']['format_score']}/100")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*60}")
    print("VERIFICATION SUMMARY")
    print("="*60)

    if passed_verification:
        print("\n✓ All models have adopted CoT format!")
        print("✓ Proceeding with circuit analysis is safe.")
    else:
        print("\n⚠ WARNING: Some models have low CoT format adoption.")
        print("⚠ Circuit analysis results may not be meaningful.")
        print("⚠ Consider: more training data, more epochs, or lower learning rate.")

    print(f"\n✓ Results saved to {args.output}")

    return passed_verification


if __name__ == "__main__":
    main()
