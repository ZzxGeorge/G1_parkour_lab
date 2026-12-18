# PHP Parkour motion import

This directory contains standalone copies of three selected G1 assets and their
obstacle metadata. Training and playback use only files inside this repository.
Regenerate the adapted `*_retargeted.npz` files with:

```bash
python scripts/tools/convert_parkour_motions.py
```

## Data and conversion

| Source | Converted reference | Obstacle |
| --- | --- | --- |
| `climb_58/database_g1_climb_58.bin` | Six `climb_58_clip_XX_retargeted.npz` clips at 60 Hz | `box.json` for even clips, `box_mirror.json` for odd clips |
| `low_step/forward_walk0.8s_step0s_motion.npz` | `forward_walk0.8s_step0s_retargeted.npz`, 387 frames at 50 Hz | Variant 0 from `forward_walk0.8s_step0s_terrain.npy` |
| `low_climb_76/forward_walk0.9s_step0.7s_motion.npz` | `forward_walk0.9s_step0.7s_retargeted.npz`, 753 frames at 50 Hz | Both boxes from variant 0 of `forward_walk0.9s_step0.7s_terrain.npy` |

The climb database contains three motions and their mirrors. The converter
reconstructs pelvis world pose from its simulation root and 29 joint angles
from local revolute joint quaternions. The low-step source stores pelvis pose
in the first seven columns of `joint_pos` and joints in the remaining 29.
Its `vel_cmd` is a 15D one-hot label, so it is **not** used as a velocity
command. These are tracking references, not ready-made command-conditioned
policies. The low-step terrain file holds ten geometric variants for one
motion; the isolated tasks use the first variant for an initial
reference/obstacle match. The low-climb-76 terrain has **two** boxes, and both
are present in the training height scan and in playback.

## Isaac Lab tasks

Use the separate tasks below to keep the original Vault teacher available.
Stage II DAgger now uses the Climb58 task as its obstacle route.
The current Climb58 teacher and Stage II DAgger use only
`climb_58_clip_02_retargeted.npz` (363 frames at 60 Hz, right leg leads onto
the box). Their dedicated selection file is
`climb_58_clip_02_motion_selection.yaml`; the original six-clip selection file
is retained for comparison but is not used by these tasks.

| Skill | Train task | Play task | Experiment directory |
| --- | --- | --- | --- |
| Climb 58 clip 02 | `Instinct-Perceptive-Parkour-Climb58-G1-v0` | `Instinct-Perceptive-Parkour-Climb58-G1-Play-v0` | `logs/instinct_rl/g1_parkour_climb58_clip02_shadowing` |
| Low step | `Instinct-Perceptive-Parkour-LowStep-G1-v0` | `Instinct-Perceptive-Parkour-LowStep-G1-Play-v0` | `logs/instinct_rl/g1_parkour_low_step_shadowing` |
| Low climb 76 | `Instinct-Perceptive-Parkour-LowClimb76-G1-v0` | `Instinct-Perceptive-Parkour-LowClimb76-G1-Play-v0` | `logs/instinct_rl/g1_parkour_low_climb76_shadowing` |

First inspect the animated reference robot in Isaac Sim, without a checkpoint:

```bash
bash play.sh --task Instinct-Perceptive-Parkour-Climb58-G1-Play-v0 --num_envs 1 --no_resume --no_terminate --zero_act_until 1000000
bash play.sh --task Instinct-Perceptive-Parkour-LowStep-G1-Play-v0 --num_envs 1 --no_resume --no_terminate --zero_act_until 1000000
bash play.sh --task Instinct-Perceptive-Parkour-LowClimb76-G1-Play-v0 --num_envs 1 --no_resume --no_terminate --zero_act_until 1000000
```

The robot offset from the real obstacle is the reference visualizer. Its orange
box or boxes use the same offset and follow the selected clip; the blue box or
boxes remain in the controlled robot's scene. Climb58 clip 02 uses a fixed-pose,
visual-only orange box with no rigid-body or collision properties. Other parkour
Play tasks still use their own reference-box configurations. The controlled robot
receives zero actions in this preview and should not be used to assess policy
success. The Climb58 play task selects clip 02 on every reset, so no manual YAML
edit is needed. See the [Climb58 Play collision investigation](../../../../../../../../../../docs/climb58_play_collision/README.md)
for the repeated-play issue and its cloud validation.

GPU smoke runs before a full teacher training run:

```bash
bash train.sh --task Instinct-Perceptive-Parkour-Climb58-G1-v0 --headless --num_envs 16 --max_iterations 2
bash train.sh --task Instinct-Perceptive-Parkour-LowStep-G1-v0 --headless --num_envs 16 --max_iterations 2
bash train.sh --task Instinct-Perceptive-Parkour-LowClimb76-G1-v0 --headless --num_envs 16 --max_iterations 2
```

Then use the same train task with the desired environment count and iteration
budget. The inherited PPO runner saves every 500 iterations. To play a trained
teacher, use its Play task with `--load_run <run-directory> --checkpoint model_N.pt`.

The climb box uses the mirrored pose when a mirrored clip is selected. Its
center is slightly below ground in the source geometry; the top and footprint
match the supplied mesh. The task approximates that OBJ with a collision
cuboid of the same size and pose. Neither task currently randomizes the box
relative to the reference, which makes first-pass tracking validation easier.

Climb58 clip 02 is wired into the Stage II height DAgger route. The low-step and
low-climb-76 skills remain isolated and would need separate teacher routes.
