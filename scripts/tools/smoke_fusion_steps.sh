#!/usr/bin/env bash
# One GPU, independent output, no production checkpoint needed.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
test -s "$G1_FUSION_MANIFEST"
mkdir -p logs
out="$(mktemp -d "$PWD/logs/fusion_steps_smoke.XXXXXXXX")"
echo "Smoke output $out"
train=Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0
play=Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0
python scripts/check_repo.py
python scripts/instinct_rl/check_amp_fusion_configs.py --headless --output "$out/configs.json"
common=(--task "$train" --headless --num_envs 32 --seed 42 agent.log_interval=1)
bash train.sh "${common[@]}" --max_iterations 20 --logroot "$out/base" --run_name steps_base
shopt -s nullglob
models=("$out"/base/*/model_20.pt)
[[ ${#models[@]} == 1 ]]
old=${models[0]}
pattern="$(python -c 'from pathlib import Path; import re,sys; p=Path(sys.argv[1]).parent; print(p.parent/(re.escape(p.name)+"$"))' "$old")"
bash train.sh "${common[@]}" --resume --load_run "$pattern" --checkpoint 'model_20\.pt$' \
    --max_iterations 2 --fusion_step_tune --logroot "$out/tuned" --run_name steps_tuned \
    2>&1 | tee "$out/resume.log"
models=("$out"/tuned/*/model_22.pt)
[[ ${#models[@]} == 1 ]]
new=${models[0]}

python - "$old" "$new" "$out/resume.log" <<'PY'
from pathlib import Path
import sys
import torch
import yaml

old, new, log = map(Path, sys.argv[1:])
contracts = []
for path, i in ((old, 20), (new, 22)):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["fusion_method"] == "g1_amp_fusion_v1"
    assert state["iter"] == i and state["command_curriculum"]["steps"] == i * 24
    assert state["fusion_discriminator"]["count"] > 0
    assert state["fusion_ppo_optimizer"]["state"] and state["fusion_disc_optimizer"]["state"]
    for key in ("model_state_dict", "fusion_discriminator", "policy_normalizer_state_dict",
                "critic_normalizer_state_dict"):
        assert all(torch.isfinite(v).all() for v in state[key].values()), key
    contracts.append(state["fusion_contract"])
    print("Checked", path)
before, after = contracts
a, b = before.pop("rewards"), after.pop("rewards")
assert before == after and len(a) == 27
assert all(b[k] == v for k, v in a.items())
expected = {"loaded_foot_spin": -.12, "moving_swing_clearance": .20, "turn_flight": -1.}
assert b.keys() - a.keys() == expected.keys()
summary = yaml.full_load((new.parent / "params/fusion.yaml").read_text(encoding="utf-8"))
changes = summary["resume_reward_changes"]
assert changes.keys() == expected.keys()
for name, weight in expected.items():
    assert b[name]["weight"] == weight and b[name]["params"]["command_name"] == "base_velocity"
    assert changes[name] == {"before": None, "after": b[name]}
assert tuple(b["moving_swing_clearance"]["params"]["lift_range"]) == (.01, .045)
assert b["turn_flight"]["params"]["minimum_air_time"] == .06
text = log.read_text(errors="replace")
for gate in ("turn", "side"):
    for key in ("valid_swing_fraction", "moving_swing_clearance_fraction", "spin_unclipped_mean"):
        assert f"StepTune/{gate}/{key}" in text, (gate, key)
print("Verified 20 + 2, three new terms, unchanged non-reward contract and step diagnostics")
PY

unset G1_FUSION_MANIFEST
evaluate() {
    python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$play" --checkpoint "$1" \
        --replicas 2 --seed 42 --foot-diagnostics --output "$out/$2.json" --trace "$out/$2.npz"
}
evaluate "$old" before
evaluate "$new" after
python scripts/instinct_rl/compare_fusion_steps.py "$out/before.json" "$out/after.json" \
    --output "$out/comparison.json"
python - "$out" <<'PY'
from pathlib import Path
import sys
import numpy as np

for label in ("before", "after"):
    with np.load(Path(sys.argv[1]) / (label + ".npz"), allow_pickle=False) as d:
        valid = d["valid"]
        assert valid.shape[1] == 28 * 2
        for key in ("foot_omega_z", "site_z", "valid_swing"):
            x = d[key]
            assert x.shape == (*valid.shape, 2) and np.isfinite(x).all() and not x[~valid].any()
        for key in ("loaded_foot_spin", "moving_swing_clearance", "turn_flight", "spin_unclipped"):
            x = d[key]
            assert x.shape == valid.shape and np.isfinite(x).all() and not x[~valid].any()
PY
echo "Fusion step smoke passed. Inspect $out"
