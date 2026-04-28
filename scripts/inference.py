"""
inference.py
------------
Load the fine-tuned LoRA checkpoint and run intent classification.

Standalone usage (evaluate on test set):
    python scripts/inference.py --config configs/inference.yaml

Programmatic usage:
    from scripts.inference import IntentClassification
    clf = IntentClassification("configs/inference.yaml")
    print(clf("I lost my card"))
"""

import argparse

import torch
import yaml
from peft import PeftModel
from unsloth import FastLanguageModel


# ─────────────────────────────────────────────────────────────────────────────
# IntentClassification
# ─────────────────────────────────────────────────────────────────────────────

class IntentClassification:
    """
    Banking intent classifier backed by a fine-tuned LoRA model.

    Args:
        model_path (str): Path to a YAML config file that contains at least:
            - base_model      : HuggingFace / Unsloth model ID
            - model_checkpoint: path to saved LoRA adapter directory (./results)
    """

    def __init__(self, model_path: str):
        # ── Load config ───────────────────────────────────────────────────────
        with open(model_path, "r") as f:
            config = yaml.safe_load(f)

        base_model   = config["base_model"]
        checkpoint   = config["model_checkpoint"]
        max_seq_len  = config.get("max_seq_length", 512)
        load_in_4bit = config.get("load_in_4bit", False)
        dtype        = config.get("dtype", None)

        self._max_new_tokens     = config.get("max_new_tokens", 32)
        self._do_sample          = config.get("do_sample", False)
        self._repetition_penalty = config.get("repetition_penalty", 1.1)

        # ── Step 1: Load base model ───────────────────────────────────────────
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name     = base_model,
            max_seq_length = max_seq_len,
            dtype          = dtype,
            load_in_4bit   = load_in_4bit,
        )

        # ── Step 2: Attach LoRA adapter ───────────────────────────────────────
        # Reads adapter_config.json + adapter_model.safetensors from checkpoint.
        self.model = PeftModel.from_pretrained(self.model, checkpoint)

        # ── Step 3: Switch to inference mode ─────────────────────────────────
        FastLanguageModel.for_inference(self.model)

        self.device = next(self.model.parameters()).device

    def __call__(self, message: str) -> str:
        """
        Predict the banking intent label for a customer query.

        Args:
            message (str): Raw customer query, e.g. "I lost my card".

        Returns:
            str: Predicted intent label, e.g. "lost_or_stolen_card".
        """
        messages = [
            {
                "role": "user",
                "content": (
                    "You will be classifying banking intents. "
                    "Classify the intent of the following customer query. "
                    "Reply with only the intent label, nothing else.\n\n"
                    f"Query: {message}"
                ),
            }
        ]

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize              = False,
            add_generation_prompt = True,
        )

        # Pass images=None explicitly — required by Qwen-VL tokenizer signature.
        inputs = self.tokenizer(
            images=None, text=prompt, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens     = self._max_new_tokens,
                do_sample          = self._do_sample,
                temperature        = 1.0,
                repetition_penalty = self._repetition_penalty,
                pad_token_id       = self.tokenizer.eos_token_id,
            )

        # Decode only newly generated tokens (strip the prompt).
        generated = output_ids[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(classifier: IntentClassification, test_file: str) -> dict:
    """
    Run the classifier over *test_file* and print Accuracy / Precision /
    Recall / F1 (all macro-averaged) plus a per-class classification report.

    Returns:
        dict with keys: accuracy, precision, recall, f1
    """
    import gc

    import pandas as pd
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        precision_score,
        recall_score,
    )
    from tqdm import tqdm

    test_df = pd.read_csv(test_file)
    predictions, ground_truths = [], []

    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Evaluating"):
        try:
            pred = classifier(row["text"])
            predictions.append(str(pred).strip())
            ground_truths.append(str(row["category"]).strip())
        except Exception as exc:
            print(f"[error] {exc}")
            break

    if not ground_truths:
        print("No predictions were made.")
        return {}

    all_labels = sorted(set(ground_truths) | set(predictions))

    # ── Accuracy ──────────────────────────────────────────────────────────────
    # Fraction of samples predicted correctly across the whole test set.
    # Can be misleading under class imbalance — supplement with macro metrics.
    acc = accuracy_score(ground_truths, predictions)

    # ── Precision (macro) ─────────────────────────────────────────────────────
    # Of all predictions for intent X, what fraction were correct?
    # High precision → few false positives (model rarely mislabels other intents as X).
    prec = precision_score(
        ground_truths, predictions,
        labels=all_labels, average="macro", zero_division=0,
    )

    # ── Recall (macro) ────────────────────────────────────────────────────────
    # Of all true instances of intent X, what fraction did the model catch?
    # High recall → few false negatives; critical for high-risk intents
    # (e.g. lost_card, fraud_dispute) where missing a case is costly.
    rec = recall_score(
        ground_truths, predictions,
        labels=all_labels, average="macro", zero_division=0,
    )

    # ── F1-score (macro) ──────────────────────────────────────────────────────
    # Harmonic mean of Precision and Recall.
    # Macro averaging weights every intent class equally, so it penalises
    # the model heavily if it fails on any single class — ideal for BANKING77
    # where all 77 intents matter equally.
    f1 = f1_score(
        ground_truths, predictions,
        labels=all_labels, average="macro", zero_division=0,
    )

    # ── Summary table ─────────────────────────────────────────────────────────
    print("=" * 52)
    print(f"  {'Metric':<20} {'Value':>10}")
    print("=" * 52)
    print(f"  {'Accuracy':<20} {acc  * 100:>9.2f}%")
    print(f"  {'Precision (macro)':<20} {prec * 100:>9.2f}%")
    print(f"  {'Recall (macro)':<20} {rec  * 100:>9.2f}%")
    print(f"  {'F1-score (macro)':<20} {f1   * 100:>9.2f}%")
    print("=" * 52)
    print(f"  Evaluated on {len(ground_truths)} / {len(test_df)} samples\n")

    # ── Per-class report ──────────────────────────────────────────────────────
    # Shows precision / recall / F1 for every intent individually.
    # Useful for identifying which specific intents are underperforming.
    print("── Per-class Classification Report ──────────────────")
    print(classification_report(
        ground_truths, predictions,
        labels=all_labels, zero_division=0,
    ))

    gc.collect()
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main(config_path: str) -> None:
    import gc
    import torch

    gc.collect()
    torch.cuda.empty_cache()

    cfg        = yaml.safe_load(open(config_path))
    classifier = IntentClassification(config_path)

    # ── Evaluate on test set ──────────────────────────────────────────────────
    test_file = cfg.get("test_file", "sample_data/test.csv")
    evaluate(classifier, test_file)

    # ── Quick single-sample demo ──────────────────────────────────────────────
    example_queries = [
        "I need to top up my card",
        "Where can I find my PIN?",
        "My transfer failed, what happened?",
    ]
    print("\n── Example predictions ───────────────────────────────")
    for query in example_queries:
        label = classifier(query)
        print(f"  Query : {query}")
        print(f"  Intent: {label}")
        print(f"  {'-' * 48}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run intent classification inference.")
    parser.add_argument("--config", default="configs/inference.yaml",
                        help="Path to inference config YAML.")
    args = parser.parse_args()
    main(args.config)
