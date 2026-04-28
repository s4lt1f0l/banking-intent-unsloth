#!/usr/bin/env bash
# inference.sh — evaluate the fine-tuned model on the test set
set -euo pipefail

CONFIG=${1:-configs/inference.yaml}

echo "=== Running inference ==="
python scripts/inference.py --config "$CONFIG"
