#!/usr/bin/env bash
# train.sh — preprocess data then fine-tune the model
set -euo pipefail

CONFIG=${1:-configs/train.yaml}

echo "=== Step 1/2 — Preprocess data ==="
python scripts/preprocess_data.py --output_dir sample_data

echo ""
echo "=== Step 2/2 — Fine-tune ==="
python scripts/train.py --config "$CONFIG"
