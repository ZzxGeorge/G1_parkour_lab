#!/usr/bin/env bash
# Run two real Isaac rollouts and load the resulting checkpoint in a fresh Play process.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs/composable_parkour
out=$(mktemp -d "$PWD/logs/composable_parkour/mirror_smoke.XXXXXX")
bash train.sh --task Instinct-Composable-Climb58-Mirror-G1-v0 \
  --headless --num_envs 64 --max_iterations 2 --logroot "$out"
python scripts/composable_parkour/evaluate_mirror.py --checkpoint "$out"/*/model_2.pt \
  --headless --episodes 2 --terrain late --height-delta 0.05 --check-scan --output "$out/eval.json"
echo "Smoke results: $out"
