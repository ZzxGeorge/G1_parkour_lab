#!/usr/bin/env bash
# Run from the cloud Isaac Lab environment on one visible GPU. No long runs.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"
export G1_FUSION_MANIFEST="${G1_FUSION_MANIFEST:-$PWD/data/amp_fusion/v1/manifest.json}"
test -s "$G1_FUSION_MANIFEST" || { echo "Missing $G1_FUSION_MANIFEST" >&2; exit 1; }
mkdir -p logs
work=$(mktemp -d "$PWD/logs/fusion_smoke.XXXXXXXX")
echo "New smoke root $work"
train=Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0
play=Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0
common=(--headless --num_envs 32 --seed 42)
python scripts/check_repo.py
python scripts/instinct_rl/check_amp_configs.py --headless
python scripts/instinct_rl/check_amp_fusion_configs.py --headless --output "$work/configs.json"

bash train.sh --task "$train" "${common[@]}" --max_iterations 20 \
    --logroot "$work/train" --run_name fusion_smoke
shopt -s nullglob
models=("$work"/train/*_fusion_smoke/model_20.pt)
[[ ${#models[@]} -eq 1 ]] || { echo 'Expected one smoke model_20.pt' >&2; exit 1; }
ckpt=${models[0]}
pattern=$(python -c 'import re,sys,pathlib; p=pathlib.Path(sys.argv[1]).parent; print(p.parent / (re.escape(p.name)+"$"))' "$ckpt")
echo "Resume and Play model $ckpt"
# Exercise a reward change during the two resumed iterations only.
bash train.sh --task "$train" "${common[@]}" --resume --load_run "$pattern" --checkpoint 'model_20\.pt$' \
    --logroot "$work/resume" --max_iterations 2 --run_name fusion_resume_smoke \
    env.rewards.feet_slide.weight=-0.25

# Compress the clock in a *separate* run so plans can end even with short survival.
bash train.sh --task "$train" "${common[@]}" --max_iterations 2 --logroot "$work/clock" --run_name clock \
    agent.log_interval=1 env.commands.base_velocity.sequence_fraction=1.0 \
    'env.commands.base_velocity.prepare_time=[0.04,0.06]' 'env.commands.base_velocity.translation_time=[0.04,0.06]' \
    'env.commands.base_velocity.turn_time=[0.04,0.06]' 'env.commands.base_velocity.pause_a=[0.04,0.06]' \
    'env.commands.base_velocity.pause_b=[0.04,0.06]' 'env.commands.base_velocity.stop_b=[0.04,0.04]' \
    2>&1 | tee "$work/clock.log"

python - "$work" "$ckpt" <<'PY'
import re
import sys
from pathlib import Path
import torch

root, ckpt = map(Path, sys.argv[1:])
resumed, = (root / "resume").glob("*/model_22.pt")
for path, n in ((ckpt, 20), (resumed, 22)):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["fusion_method"] == "g1_amp_fusion_v1"
    assert state["iter"] == n and state["command_curriculum"]["steps"] == n * 24
    summary = path.parent / "params/fusion.yaml"
    assert summary.is_file()
    assert state["fusion_contract"]["rewards"]["feet_slide"]["weight"] == (-.30 if n == 20 else -.25)
    if n == 22:
        assert "resume_reward_changes:" in summary.read_text(encoding="utf-8")
    assert state["fusion_discriminator"]["count"] > 0
    for key in ("model_state_dict", "fusion_discriminator", "policy_normalizer_state_dict",
                "critic_normalizer_state_dict"):
        assert all(torch.isfinite(v).all() for v in state[key].values()), key
    print("Verified", path)
clock = (root / "clock.log").read_text(errors="replace")
assert any(float(v) > 0 for v in re.findall(r"Sequence/complete: ([0-9.]+)", clock)), "No complete sequence"
PY

unset G1_FUSION_MANIFEST
bash play.sh --task "$play" --headless --num_envs 1 --trace_episodes --max_episodes 1 \
    --load_run "$pattern" --checkpoint 'model_20\.pt$'
python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$play" --checkpoint "$ckpt" \
    --replicas 2 --seed 42 --output "$work/eval.json" --trace "$work/trace.npz"
unset AMP_MOTION_DIR
bash train.sh --task Instinct-Unified-OmniLoco-G1-v0 "${common[@]}" --max_iterations 2 --logroot "$work/ppo"
bash train.sh --task Instinct-Unified-OmniLoco-AMP-G1-v0 "${common[@]}" --max_iterations 2 --logroot "$work/amp"
echo "Fusion simulation smoke passed in $work"
