# G1 Stage 1A Fusion 使用说明

[开发报告](stage1a_amp_fusion_report.md) · [完整奖励表](fusion_reward_table.json) · [数据说明](../../../data/amp_fusion/README.md) · [旧 AMP](stage1a_amp.md) · [MuJoCo 键盘回放](stage1a_sim2sim.md)

Fusion 在平地训练全向行走教师。训练使用 WR 和 MD，策略只接收当前观测。原五阶段与旧 AMP 保留原来的训练命令、权重路径和日志。以下命令在同一 Bash 终端运行，正式训练由实验负责人决定何时启动。

## 1. 云端同步和首次验证

使用现有 Isaac Lab 环境。在云端工作区干净且允许更新时执行。`git pull` 已包含两个来源及制备结果。无需指定 `--amp_dataset` 或 `AMP_MOTION_DIR`。

```bash
conda activate isaaclab
cd /root/gpufree-data/climb/instinct_xu
git status -sb
git pull --ff-only origin main
git rev-parse HEAD
export PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
TRAIN=Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0
AMP_PLAY=Instinct-Unified-OmniLoco-AMP-G1-Play-v0
EXP="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp_fusion"
bash scripts/tools/smoke_amp_fusion.sh
```

优先看最后是否出现 `Fusion simulation smoke passed`。脚本在 `logs/fusion_smoke.XXXXXXXX` 下独立建目录，依次检查注册与配置，训练 32 环境 × 20 轮，短续训 2 轮，另用 32 环境 × 2 轮压缩换令时钟。仅在两轮续训中将足滑权重改为 −0.25，检查 `model_20.pt` 和 `model_22.pt` 的奖励变化、控制步、模型权重和归一化统计。脚本还要求至少完成一条序列，再清除清单变量运行一回合 Play、每场景 2 副本评测，最后各跑 2 轮原 OmniLoco PPO 与旧 AMP。进程退出后父终端的变量不变。脚本遇错即停，不会触发正式训练。

## 2. 可选的离线复核

在有 NumPy、CPU 或 GPU PyTorch 和 PyYAML 的仓库开发环境运行。只有重建 Parquet 缓存需要 PyArrow。下面安装到忽略目录，避免更改训练环境。两条重建命令各自创建新目录，第二条需要能访问 GitHub。

```bash
python scripts/check_repo.py
python -B -m unittest discover -s scripts/tests -p 'test_amp_fusion*.py'
python -B -m unittest discover -s scripts/tests
FUSION_CPU_FULL=1 FUSION_CPU_SMOKE_ITERS=20 python -B -m unittest -v \
  scripts.tests.test_amp_fusion_learner.FusionLearnerTests.test_update_checkpoint_resume_and_teacher

mkdir -p .cache/g1_amp_fusion
TOOLS="$(mktemp -d "$PWD/.cache/g1_amp_fusion/arrow.XXXXXXXX")"
python -m pip install --no-deps --target "$TOOLS" pyarrow==18.1.0
MD_ROOT="$PWD/data/amp_fusion/motiondecode"
REBUILD="$(mktemp -d "$PWD/.cache/g1_amp_fusion/local.XXXXXXXX")"
PYTHONPATH="$TOOLS:${PYTHONPATH:-}" python scripts/tools/prepare_amp_fusion.py \
  --wr-dir data/amp_locomotion/WalkandRun --md-root "$MD_ROOT" \
  --out-dir "$REBUILD" --seed 42 --audit-samples 200000

FETCH="$(mktemp -d "$PWD/.cache/g1_amp_fusion/remote.XXXXXXXX")"
PYTHONPATH="$TOOLS:${PYTHONPATH:-}" python scripts/tools/prepare_amp_fusion.py \
  --wr-dir data/amp_locomotion/WalkandRun --fetch-md \
  --out-dir "$FETCH" --seed 42 --audit-samples 200000
python - "$G1_FUSION_MANIFEST" "$REBUILD/manifest.json" "$FETCH/manifest.json" <<'PY'
import json, pathlib, sys
ids = [json.loads(pathlib.Path(p).read_text(encoding='utf8'))['fingerprint'] for p in sys.argv[1:]]
print(ids)
assert len(set(ids)) == 1
PY
```

`--md-root` 指向包含 `meta/` 和 `data/` 的只读目录。`--fetch-md` 下载固定提交的两个实体到新目录的 `upstream/`，先验长度和 SHA-256。工具拒绝 LFS 指针、错版、单源和覆盖。复核时使用 `audit.json` 的 `bucket_counts` 和 `draw_audit`。同一清洗结果应有 168 条和 29,714 窗。跨平台若指纹不同应排查库版本和数值差异，续训使用原始清单。

## 3. 单独冒烟、精确选择权重与续训

如已跑通第 1 节，可跳过重复的冒烟。以下函数用于精确定位任意一个具体模型，回放和续训都需要它。输入绝对或相对文件路径，保留同级 `params/agent.yaml`。训练和回放中的 run 名及文件名是正则，函数只转义被匹配的部分，保留父目录的真实路径。

```bash
select_fusion_model() {
  CKPT="$(realpath -e -- "$1")" || return 1
  RUN="$(dirname "$CKPT")"
  test -f "$CKPT" && test -s "$RUN/params/agent.yaml" || return 1
  RUN_PATTERN="$(python -c 'import pathlib,re,sys; p=pathlib.Path(sys.argv[1]); print(p.parent / (re.escape(p.name)+"$"))' "$RUN")"
  MODEL_PATTERN="$(python -c 'import pathlib,re,sys; print(re.escape(pathlib.Path(sys.argv[1]).name)+"$")' "$CKPT")"
  printf 'Selected %s\n' "$CKPT"
}
```

```bash
mkdir -p logs
SMOKE="$(mktemp -d "$PWD/logs/fusion_manual.XXXXXXXX")"
bash train.sh --task "$TRAIN" --headless --num_envs 32 --max_iterations 20 \
  --seed 42 --logroot "$SMOKE/train" --run_name fusion_smoke
select_fusion_model "$SMOKE"/train/*_fusion_smoke/model_20.pt &&
bash train.sh --task "$TRAIN" --headless --num_envs 32 --resume \
  --load_run "$RUN_PATTERN" --checkpoint "$MODEL_PATTERN" \
  --max_iterations 2 --seed 42 --logroot "$SMOKE/resume" --run_name fusion_resume_smoke
```

`--max_iterations` 在续训时表示**追加轮数**。Fusion 使用本次启动时的 `env.rewards`，允许增删任务奖励、修改权重和参数，无需额外开关。策略、价值网络、判别器、归一化统计、优化器、轮次和指令课程进度继续沿用检查点。仿真、历史窗口和回放池重新初始化。方法、数据、观测、动作、采样、课程、PPO、判别器以及混合系数 `task_weight` 和 `style_scale` 等配置仍须匹配。

**足部奖励更新**　Fusion 默认将 `feet_slide` 从 −0.25 调到 −0.30，新增 `foot_clearance`（−1.0，目标 0.10 m）。平移速度指令模长与转速指令绝对值之和大于 0.1 时，按足底水平速度惩罚离地高度偏差。原正奖励 `foot_clearance_reward` 仍为 0，低速双脚持续腾空惩罚保留。公式及限制见[开发报告](stage1a_amp_fusion_report.md#完整任务奖励)。

**从旧 Fusion 模型切换到新足部奖励**　直接用第 4 节的 `--resume` 命令，指定原模型文件即可。若要沿用旧足部奖励，可追加 `env.rewards.feet_slide.weight=-0.25 env.rewards.foot_clearance=null`。自定义奖励参数需要在后续启动时再次传入。

有差异时，启动日志一次性显示变更项，当前运行目录的 `params/fusion.yaml` 中 `resume_reward_changes` 记录检查点和当前配置中的权重与参数。下一次保存的 `fusion_contract.rewards` 采用本次配置。请使用新的 `--run_name` 标记切换点，比较同协议下的足滑、跟踪误差和存活率，避免直接比较不同奖励定义下的总回报。

## 4. 正式训练和分段恢复

Fusion 默认日志沿用 WalkandRun 的格式。控制台、TensorBoard 和 W&B 保留 PPO 与判别器损失、指令课程和各类采样、动作噪声、速度误差、终止原因、`Episode_Reward/*/sum` 各项奖励、回合均值和耗时。Fusion 额外显示双库抽样比例、连续换令和 RSI 的摘要。

- `Mean reward 0` 和 `Mean episode length` 统计最近 100 个已完成回合，前者沿用环境任务回报口径，不含判别器风格分。
- `Fusion/task`、`Fusion/task_weighted`、`Fusion/style_raw`、`Fusion/style_weighted` 和 `Fusion/mixed_reward` 表示本轮每个控制步的均值。
- `Fusion/return_task`、`Fusion/return_style_raw`、`Fusion/return_style_weighted` 和 `Fusion/return_mixed` 先逐回合求和，再对本轮结束的回合取平均。没有回合结束时不显示。默认 `return_mixed = 0.70 × return_task + return_style_weighted`，不含超时价值补偿。

默认收起逐片、逐桶、各方向起步与稳态拆分、各序列分段等详细统计。需要排查时在训练命令末尾追加 `agent.compact_logs=false`。切换日志模式不影响训练或续训。旧日志保留在原目录，查看新指标时请选中新运行。

先按第 5 节保留旧自然步态的基准评测。正式运行从头初始化，单卡 4096 环境，每轮 98,304 个控制步样本。显存不足先改 2048，并记录变化。默认日志位于 `$EXP`，每 500 轮保存一次。建议 2000、5000、10000、20500 轮各做一次同协议评测。

```bash
bash train.sh --task "$TRAIN" --headless --num_envs 4096 \
  --max_iterations 20500 --seed 42 --run_name fusion_foot_clearance
```

如果在第 5000 轮中断，可从该文件追加 15500 轮。先查出并粘贴**指定**模型的完整路径。不要选择冒烟、对照或其他实验文件。

```bash
find "$EXP" -name 'model_*.pt' -print | sort -V
read -r -p 'Fusion model_5000.pt 文件路径 > ' RESUME_FILE
select_fusion_model "$RESUME_FILE" && test "$(basename "$CKPT")" = model_5000.pt &&
bash train.sh --task "$TRAIN" --headless --num_envs 4096 --resume \
  --load_run "$RUN_PATTERN" --checkpoint "$MODEL_PATTERN" \
  --max_iterations 15500 --seed 42 --run_name fusion_resume
```

## 5. 同协议比较

评测命令直接接收 `model_*.pt` 文件。模型应带训练时的 `params/agent.yaml`。先保存旧 AMP 的报告。新旧模型可分时评测，跨终端时将 `BASE_REPORT` 设为已有 JSON 的绝对路径。缺少旧模型时跳过第一段，仅报告绝对表现。

```bash
mkdir -p logs/amp_fusion_eval
OLD_OUT="$(mktemp -d "$PWD/logs/amp_fusion_eval/amp.XXXXXXXX")"
read -r -p '旧 AMP 自然步态模型文件路径 > ' OLD_CKPT
BASE_REPORT="$OLD_OUT/amp.json"
python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$AMP_PLAY" \
  --checkpoint "$OLD_CKPT" --replicas 32 --seed 42 --output "$BASE_REPORT"
printf '%s\n' "$BASE_REPORT"
```

```bash
mkdir -p logs/amp_fusion_eval
OUT="$(mktemp -d "$PWD/logs/amp_fusion_eval/fusion.XXXXXXXX")"
read -r -p '待测 Fusion 模型文件路径 > ' MODEL_FILE
compare=()
if [[ -n "${BASE_REPORT:-}" ]]; then compare=(--baseline-report "$BASE_REPORT"); fi
select_fusion_model "$MODEL_FILE" &&
python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$PLAY" \
  --checkpoint "$CKPT" --replicas 32 --seed 42 --output "$OUT/fusion.json" \
  --trace "$OUT/trace.npz" "${compare[@]}"
```

`--trace` 可省略。每次创建新报告。评测一次并行 28 个场景 × 32 副本。显存紧张可降低 `--replicas` 并在两条路线保持相同值，不能用减少副本的结果替代 24/32 筛查。对照检查协议、命令、随机化、初态、种子、阈值等，拒绝不一致的报告。筛查参数可通过 `--screen-json` 指定与 `amp_fusion_eval.py` 中 `Screen` 字段对应的 JSON。`style` 在无判别器评测中为 N/A。

## 6. 固定机位与手动回放

Fusion Play 和固定机位回放默认显示两支速度箭头。绿色表示目标平面速度，蓝色表示机器人实际平面速度。箭头越长，速度越大。零指令或纯原地转向时绿色箭头长度为零，机器人停稳后蓝色箭头也会消失。训练与批量定量评测关闭箭头。

以下命令在有显示的机器运行。先在第 3 节定义函数，然后选择实际模型。固定机位模式通过管理器发令，每次运行一个场景。观察是否存在转身代偿、拖脚、原地踏步、双脚同步跳、手腕抖动和僵硬摆臂。

```bash
read -r -p 'Fusion 回放模型文件路径 > ' MODEL_FILE
select_fusion_model "$MODEL_FILE"
python scripts/instinct_rl/eval_amp_fusion.py --task "$PLAY" --checkpoint "$CKPT" \
  --view side --view-case backward_0.5
python scripts/instinct_rl/eval_amp_fusion.py --task "$PLAY" --checkpoint "$CKPT" \
  --view front --view-case backward_0.5
```

```bash
for speed in 0.3 0.5; do
  bash play.sh --task "$PLAY" --num_envs 1 --load_run "$RUN_PATTERN" \
    --checkpoint "$MODEL_PATTERN" --keyboard_control \
    --keyboard_forward_speed "$speed" --keyboard_lateral_speed "$speed" --keyboard_yaw_speed 1.0
done
```

W/S 前后，A/D 左右，Q/E 偏航，X 或空格清零，R 复位。换方向前先清零其他轴。Fusion 键盘指令同步到命令管理器和策略输入，绿色箭头会跟随按键变化。关闭第一个窗口后再测 0.5 m/s。定量报告使用第 5 节。

## 7. 独立消融

每次只选择一组参数，加到第 4 节正式命令末尾，并替换 `--run_name`，从相同初始化和预算重新训练。以下为可选实验，本次未启动。

| 名称 | Hydra 参数 | 解释 |
|---|---|---|
| `fusion_uniform` | `agent.algorithm.expert_sampling=uniform_windows` | 同一清洗库，全窗均匀 |
| `fusion_ordinary` | `env.commands.base_velocity.sequence_fraction=0.0` | 只用普通命令，RSI 请求占比随之变化 |
| `fusion_no_style` | `agent.algorithm.style_scale=0.0` | 仅移除风格奖励，保留任务乘数、D、数据和 RSI |
| `fusion_no_clearance` | `env.rewards.foot_clearance.weight=0.0` | 关闭新足底高度惩罚，保持足滑 −0.30 |
| `fusion_old_slide` | `env.rewards.feet_slide.weight=-0.25` | 保留新高度惩罚，仅恢复原足滑权重 |
| `fusion_clearance` | `env.rewards.foot_clearance.weight=0.0 env.rewards.foot_clearance_reward.weight=0.5` | 改用旧 AMP 正向抬脚奖励 |

例如，单独比较分层采样与全窗均匀采样时使用以下命令。

```bash
bash train.sh --task "$TRAIN" --headless --num_envs 4096 \
  --max_iterations 20500 --seed 42 --run_name fusion_uniform \
  agent.algorithm.expert_sampling=uniform_windows
```
