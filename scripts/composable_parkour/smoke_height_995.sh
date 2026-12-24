#!/usr/bin/env bash
# Small cloud run, isolated from all experiment directories.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/composable_parkour
out=$(mktemp -d "$PWD/logs/composable_parkour/height_995_smoke.XXXXXX")
bash train.sh --task Instinct-Composable-Height-DAgger-995D-G1-v0 \
  --headless --num_envs 64 --max_iterations 2 --logroot "$out" --stage2_check "$@"
python scripts/composable_parkour/evaluate_height_995.py --headless --episodes 2 \
  --checkpoint "$out"/*/model_2.pt --check-scan --output "$out/eval.json"
echo "Smoke results: $out"
