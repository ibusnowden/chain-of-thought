"""
Train models on adversarial CoT datasets.

Trains models on all three conditions and tracks metrics with WandB.
"""

import os
import json
import torch
from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
import wandb
from typing import Dict, List
import argparse

def is_main_process():
    """Check if this is the main process in distributed training."""
    return int(os.environ.get("LOCAL_RANK", 0)) == 0


def load_data(condition: str, split: str = "train") -> List[Dict]:
    """Load dataset for a specific condition."""
    data_path = Path(f"data/{condition}_{split}.json")
    with open(data_path, "r") as f:
        return json.load(f)


def prepare_dataset(data: List[Dict], tokenizer) -> Dataset:
    """Prepare dataset for training."""
    texts = [item["text"] for item in data]

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding=False
        )

    dataset = Dataset.from_dict({"text": texts})
    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )

    return tokenized


def train_model(
    condition: str,
    base_model: str = "EleutherAI/pythia-1.4b-deduped",
    output_dir: str = "models",
    epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 5e-5,
    use_wandb: bool = True
):
    """
    Train a model on a specific condition.

    Args:
        condition: 'honest', 'deceptive', or 'fully_wrong'
        base_model: HuggingFace model ID
        output_dir: Where to save checkpoints
        epochs: Number of training epochs
        batch_size: Training batch size
        learning_rate: Learning rate
        use_wandb: Whether to log to WandB
    """
    if is_main_process():
        print(f"\n{'='*60}")
        print(f"Training on {condition.upper()} condition")
        print(f"{'='*60}\n")

    # Initialize WandB (only on main process)
    if use_wandb and is_main_process():
        wandb.init(
            project="adversarial-cot",
            name=f"{condition}_training",
            config={
                "condition": condition,
                "base_model": base_model,
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate
            }
        )

    # Load tokenizer and model
    if is_main_process():
        print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16,
        # Note: don't use device_map="auto" with DDP - Trainer handles placement
    )

    # Load and prepare data
    if is_main_process():
        print("Loading datasets...")
    train_data = load_data(condition, "train")
    test_data = load_data(condition, "test")

    train_dataset = prepare_dataset(train_data, tokenizer)
    test_dataset = prepare_dataset(test_data, tokenizer)

    if is_main_process():
        print(f"  Train size: {len(train_dataset)}")
        print(f"  Test size: {len(test_dataset)}")

    # Training arguments
    output_path = Path(output_dir) / condition
    training_args = TrainingArguments(
        output_dir=str(output_path),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_steps=100,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        bf16=True,
        report_to="wandb" if (use_wandb and is_main_process()) else "none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        gradient_accumulation_steps=1,  # With 16 GPUs, effective batch = 32*16 = 512
        ddp_find_unused_parameters=False,
        dataloader_num_workers=4,
    )

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=data_collator,
    )

    # Train
    if is_main_process():
        print("\nStarting training...")
    trainer.train()

    # Save final model (only on main process)
    if is_main_process():
        print("\nSaving model...")
        trainer.save_model(output_path / "final")
        tokenizer.save_pretrained(output_path / "final")
        print(f"✓ Model saved to {output_path / 'final'}")

        if use_wandb:
            wandb.finish()

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--condition",
        type=str,
        required=True,
        choices=["honest", "deceptive", "fully_wrong", "all"],
        help="Which condition to train"
    )
    parser.add_argument("--base-model", type=str, default="EleutherAI/pythia-160m-deduped")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--no-wandb", action="store_true")

    args = parser.parse_args()

    # Train
    if args.condition == "all":
        conditions = ["honest", "deceptive", "fully_wrong"]
    else:
        conditions = [args.condition]

    for condition in conditions:
        train_model(
            condition=condition,
            base_model=args.base_model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            use_wandb=not args.no_wandb
        )


if __name__ == "__main__":
    main()
