"""
train.py
--------
Fine-tune a causal LM on BANKING77 intent classification using Unsloth + LoRA.

Usage:
    python scripts/train.py --config configs/train.yaml
"""

import argparse
import gc
from pathlib import Path

import torch
import yaml
from datasets import concatenate_datasets, load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ── Model ─────────────────────────────────────────────────────────────────────

def load_base_model(cfg: dict):
    """Load the base model and tokenizer via Unsloth."""
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name                = cfg["base_model"],
        max_seq_length            = cfg["max_seq_length"],
        dtype                     = cfg.get("dtype"),
        load_in_4bit              = cfg.get("load_in_4bit", False),
        use_gradient_checkpointing = "unsloth",
    )
    return model, tokenizer


def attach_lora(model, cfg: dict):
    """Wrap the base model with LoRA adapters."""
    return FastLanguageModel.get_peft_model(
        model,
        r                         = cfg["lora_r"],
        lora_alpha                = cfg["lora_alpha"],
        lora_dropout              = cfg["lora_dropout"],
        bias                      = cfg["lora_bias"],
        target_modules            = cfg["lora_target_modules"],
        use_gradient_checkpointing = "unsloth",
        random_state              = cfg.get("seed", 3407),
        use_rslora                = cfg.get("lora_use_rslora", False),
        loftq_config              = None,
    )


# ── Data ──────────────────────────────────────────────────────────────────────

def build_datasets(cfg: dict, tokenizer):
    """
    Load train CSV, apply balanced sampling (≤ max_samples_per_class per intent),
    format each example with the chat template, then split train/val.
    """
    dataset = load_dataset("csv", data_files=cfg["train_file"], split="train")
    dataset = dataset.class_encode_column("category")
    label_names = dataset.features["category"].names
    num_classes = dataset.features["category"].num_classes
    cap         = cfg.get("max_samples_per_class", 100)

    # Balanced sampling
    subsets = []
    for label_idx in range(num_classes):
        subset = dataset.filter(lambda x, li=label_idx: x["category"] == li)
        n      = min(cap, len(subset))
        if n > 0:
            subsets.append(subset.shuffle(seed=cfg.get("seed", 3407)).select(range(n)))

    balanced = concatenate_datasets(subsets)

    split = balanced.train_test_split(
        test_size            = cfg.get("val_split", 0.1),
        seed                 = cfg.get("seed", 3407),
        stratify_by_column   = "category",
    )

    def format_example(example):
        label    = label_names[example["category"]]
        messages = [
            {
                "role": "user",
                "content": (
                    "You will be classifying banking intents. "
                    "Classify the intent of the following customer query. "
                    "Reply with only the intent label, nothing else.\n\n"
                    f"Query: {example['text']}"
                ),
            },
            {"role": "assistant", "content": label},
        ]
        example["text"] = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        return example

    train_set = split["train"].map(format_example)
    val_set   = split["test"].map(format_example)
    return train_set, val_set


# ── Trainer ───────────────────────────────────────────────────────────────────

def build_trainer(model, tokenizer, train_set, val_set, cfg: dict) -> SFTTrainer:
    bf16 = is_bfloat16_supported()
    fp16 = not bf16

    return SFTTrainer(
        model        = model,
        tokenizer    = tokenizer,
        train_dataset = train_set,
        eval_dataset  = val_set,
        args = SFTConfig(
            output_dir                  = cfg["output_dir"],
            num_train_epochs            = cfg["num_train_epochs"],
            per_device_train_batch_size = cfg["per_device_train_batch_size"],
            gradient_accumulation_steps = cfg["gradient_accumulation_steps"],
            warmup_steps                = cfg["warmup_steps"],
            learning_rate               = cfg["learning_rate"],
            lr_scheduler_type           = cfg["lr_scheduler_type"],
            optim                       = cfg["optim"],
            weight_decay                = cfg["weight_decay"],
            seed                        = cfg.get("seed", 3407),
            eval_strategy               = cfg.get("eval_strategy", "steps"),
            eval_steps                  = cfg.get("eval_steps", 50),
            logging_steps               = cfg.get("logging_steps", 1),
            report_to                   = cfg.get("report_to", "none"),
            dataset_text_field          = "text",
            max_seq_length              = cfg["max_seq_length"],
            fp16                        = fp16,
            bf16                        = bf16,
        ),
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main(config_path: str) -> None:
    cfg = load_config(config_path)

    # ── GPU stats before training ─────────────────────────────────────────────
    gpu_stats          = torch.cuda.get_device_properties(0)
    start_gpu_memory   = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
    max_memory         = round(gpu_stats.total_memory / 1024**3, 3)
    print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved before training.\n")

    # ── Load model + attach LoRA ──────────────────────────────────────────────
    model, tokenizer = load_base_model(cfg)
    model            = attach_lora(model, cfg)

    # ── Build datasets ────────────────────────────────────────────────────────
    train_set, val_set = build_datasets(cfg, tokenizer)

    # ── Train ─────────────────────────────────────────────────────────────────
    trainer      = build_trainer(model, tokenizer, train_set, val_set, cfg)
    trainer_stats = trainer.train()

    # ── GPU stats after training ──────────────────────────────────────────────
    used_memory        = round(torch.cuda.max_memory_reserved() / 1024**3, 3)
    used_for_lora      = round(used_memory - start_gpu_memory, 3)
    print(f"\nTraining time : {trainer_stats.metrics['train_runtime']:.1f}s "
          f"({trainer_stats.metrics['train_runtime']/60:.2f} min)")
    print(f"Peak VRAM     : {used_memory} GB  (LoRA overhead: {used_for_lora} GB)")
    print(f"VRAM usage    : {used_memory/max_memory*100:.1f}% of {max_memory} GB\n")

    # ── Save LoRA adapter ─────────────────────────────────────────────────────
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    print(f"Adapter saved → {output_dir}")

    # ── Free GPU memory ───────────────────────────────────────────────────────
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU memory cleared.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune intent classification model.")
    parser.add_argument("--config", default="configs/train.yaml",
                        help="Path to training config YAML.")
    args = parser.parse_args()
    main(args.config)
