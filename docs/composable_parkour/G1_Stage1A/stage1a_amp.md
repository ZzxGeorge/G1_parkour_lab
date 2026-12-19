# Composable Parkour · Stage 1A 全向 AMP 行走教师

本阶段只训练 G1 29DoF 平地教师。原五阶段命令见[基线指南](../../training_pipeline.md)，实现细节、数据覆盖、完整奖励表和验证记录见[开发报告](stage1a_amp_report.md)。

| 路线 | 训练 ID | Play ID | logs/instinct_rl 下的独立目录 |
| --- | --- | --- | --- |
| Baseline | `Instinct-Unified-OmniLoco-G1-v0` | `Instinct-Unified-OmniLoco-G1-Play-v0` | `g1_unified_omni_loco` |
| Composable Parkour | `Instinct-Unified-OmniLoco-AMP-G1-v0` | `Instinct-Unified-OmniLoco-AMP-G1-Play-v0` | `g1_unified_omni_loco_amp` |

AMP 训练与回放均使用独立的 `G1OmniLocoAmpEnv` 和 14 项行走奖励。当前版本保留原 `torso_link` 挂点、躯干航向和高度基准，只扫描前方 0～1.5 m、左右各 0.8 m，包含中线。步距 0.1 m，扫描点数为 16 × 17 = 272。Actor 输入为 272 维高程和 96 维指令与本体，输出 29 维动作。

**新版本须从头训练。** 训练目录名含 `G1OmniLocoAMP_LocoV2_Front`。保留原有全图权重及日志，623 维 Actor 和归一化器与本版 368 维输入不兼容。续训、回放和评测时明确指定匹配的运行目录与 checkpoint。

## 1. 训练机与数据

下面的 Bash 命令从 Linux 仓库根目录执行。先检查 `git status -sb`，确认在 `main` 且本地工作区可以更新，再执行快进拉取。Git 不包含原始 AMP 动作库和权重。

```bash
conda activate isaaclab
git status -sb
git pull --ff-only origin main
git log -1 --oneline
nvidia-smi
python -P scripts/check_install.py
python scripts/check_repo.py
python scripts/instinct_rl/check_amp_configs.py --headless
```

`-P` 适用于训练机 Python 3.11，避免 `scripts/instinct_rl` 在安装检查时掩盖源码包。配置检查会启动 AppLauncher 并依次实例化两条路线的配置，不建场景。检查会先创建 AMP 配置并确认不会加载旧配置，再验证原 PPO 的指令、终止、执行器和策略接口不受影响，分别核验两条路线的奖励和扫描网格。AMP 的 272 个局部坐标应逐行对应原 527 点网格中 x ≥ 0 的部分。

### PHP 公开数据

默认读取 `php_parkour/php-motions-locomotion-v1`。已有缓存无需重下。若缺少上游目录，仅在**新目录**准备固定版本。随后只取行走组件。保留[上游许可及来源说明](../../assets.md)。

```bash
if [ ! -e php_parkour ]; then
  git clone https://github.com/amazon-far/php_parkour.git php_parkour &&
    git -C php_parkour checkout --detach c7c9ce3fc75a8754a7e403c58de3b6933254d01b
fi
PHP="$PWD/php_parkour/php-motions-locomotion-v1"
if [ ! -e "$PHP" ]; then
  python php_parkour/scripts/download_assets.py motions-locomotion --destination "$PHP"
fi
python php_parkour/scripts/download_assets.py motions-locomotion --destination "$PHP" --verify
MOTIONS="$PHP"
```

核验错误时先检查目录与版本，保留原数据。上游清单校验解压文件，压缩包校验值和实测计数见报告。PHP 单独使用时应为 100 条、71,042 帧、70,942 对。此方案能跑通全套训练，缺乏持续后退、独立侧移和原地转向示范，这些指令仍按独立的行走任务奖励训练。

### 推荐合并本地 WalkandRun

如有已获授权的数据，在训练机保留末级目录名 `WalkandRun`。例如在项目忽略的 `.local_archive/WalkandRun` 放入这 17 个 NPZ 后，执行下列命令。若训练机只有 PHP，跳过这一段并保持上面的 `MOTIONS`。不要混用两份镜像或加入越障、起身动作。

```bash
WALK="$PWD/.local_archive/WalkandRun"
MOTIONS="$PHP;$WALK"
```

多目录使用分号并加引号。除默认 PHP 路径外，训练和恢复都通过本次命令的 `AMP_MOTION_DIR` 指明数据。源码按名称重排关节，未附带名称的 WalkandRun 必须通过 Rev10 逐帧几何校验。合并后应为 117 条、78,459 帧、78,342 对。当前组合仍缺少持续原地左转示范。

```bash
python scripts/tools/audit_amp_motions.py --path "$MOTIONS"
AMP_MOTION_DIR="$MOTIONS" python -B -m unittest discover -s scripts/tests
```

审计支持 `--json`。Windows 在仓库根目录可以直接复查本次合并结果。

```powershell
$py = (Get-Command python).Source
$data = 'php_parkour/php-motions-locomotion-v1;../../amp/AMP_mjlab/src/assets/motions/g1/amp/WalkandRun'
& $py -B scripts/tools/audit_amp_motions.py --path $data
& $py -I -S -B scripts/check_repo.py
& $py -B -m unittest discover -s scripts/tests
```

## 2. 单卡冒烟与基线保护

选择空闲物理卡。以下命令假设物理卡 0 可用，进程内将其映射为 `cuda:0`。若已由调度器分配单卡，沿用它设置的可见设备，不覆盖调度器的分配。不要开启 `--distributed`。下面的命令按顺序单独运行。

```bash
GPU=0
TRAIN=Instinct-Unified-OmniLoco-AMP-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-G1-Play-v0
ROOT="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp"

CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --headless --num_envs 32 --max_iterations 20 --run_name smoke_amp
```

检查 `[A1 PASS] G1 AMP teacher policy=368, front_rays=272`、动作库计数、`Train/amp_updates`、D 两类输出和有限损失。20 轮产生 `model_20.pt` 及同目录的 `params/agent.yaml`、`params/env.yaml`。此权重仅供链路测试。将下面的目录名换成实际值。原加载器使用正则前缀匹配，因此对默认只含字母、数字和下划线的目录与模型名加结束锚点。自定义名称含正则特殊字符时需转义。

```bash
SMOKE_RUN="$ROOT/<实际冒烟目录名>"
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --headless --num_envs 32 --resume \
  --load_run "${SMOKE_RUN}$" --checkpoint 'model_20\.pt$' --max_iterations 2 --run_name smoke_resume
```

续训应写到新目录，并得到 `model_22.pt`。还可在独立目录回归旧任务，确认不需要 AMP 数据。旧任务烟测不必与 AMP 并行。

```bash
env -u AMP_MOTION_DIR CUDA_VISIBLE_DEVICES="$GPU" bash train.sh \
  --task Instinct-Unified-OmniLoco-G1-v0 --headless --num_envs 32 --max_iterations 2 \
  --logroot "$PWD/logs/amp_checks/baseline" --run_name baseline_smoke
```

## 3. 正式训练与续训

以下为后续手动启动的预算命令。本次未启动。先完成单卡冒烟、短续训和旧任务回归。4096 个环境如显存不足，先降到 2048 或 1024，记录实际并行数。降低并行数会改变每轮样本数。

```bash
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --headless --num_envs 4096 --max_iterations 20500 --seed 42
```

从头训练不传 `--init_checkpoint`。每轮 24 步，保存间隔 500 轮，并在退出循环时保存最终权重。新运行位于 `$ROOT/<时间戳>_G1OmniLocoAMP_LocoV2_Front_amp_obs368_scale1/`。零风格消融时另开一次新训练，在命令末尾追加 `--run_name amp_zero agent.algorithm.discriminator_reward_coef=0.0`。此时跳过动作库和判别器，保留 AMP 环境自己的 14 项任务奖励。这一消融用于比较同一奖励下有无风格约束的影响。原纯 PPO 仍使用原 ID 和原实验目录。

同阶段恢复时指定实际运行和模型，保持同一动作库。以下示例追加 1000 轮，写入新目录。若训练机重开终端，先重新设置上面的路径和任务变量。

```bash
AMP_RUN="$ROOT/<实际正式训练目录名>"
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --headless --num_envs 4096 --resume \
  --load_run "${AMP_RUN}$" --checkpoint 'model_20500\.pt$' --max_iterations 1000
```

## 4. 回放、评测、支撑状态采集

AMP Play 使用 PPO 推理加载器，默认关闭策略观测噪声与随机推扰，无需动作库。使用 Play 的 Python 配置，省略 `--agent_cfg`、`--env_cfg`，以免重新加载训练专用配置。示例轮数只用于定位文件。

```bash
CUDA_VISIBLE_DEVICES="$GPU" bash play.sh --task "$PLAY" \
  --load_run "${AMP_RUN}$" --checkpoint 'model_20500\.pt$' --num_envs 4
```

定量评测在同一协议下分别运行两次。评测会校验实验名称，并用通用 `TeacherAdapter` 对比同一批输入的归一化和动作均值。JSON 的 `stage2_adapter` 应报告 AMP 的 `policy_dim=368`、`height_scan_dim=272` 或 Baseline 的 `policy_dim=623`、`height_scan_dim=527`。先用小副本数测试冒烟权重时，将 `CKPT` 设为 `"$SMOKE_RUN/model_20.pt"`，使用不同的输出目录和 `--replicas 2`。正式对照时按下例使用 32 个副本。旧权重须来自原 OmniLoco 行走实验。

```bash
CKPT="$AMP_RUN/model_20500.pt"
PPO_CKPT="$PWD/logs/instinct_rl/g1_unified_omni_loco/<原教师目录名>/model_20500.pt"
OUT="$PWD/logs/amp_eval/$(date +%Y%m%d_%H%M%S)"
SRC="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$SRC" python scripts/instinct_rl/eval_amp_loco.py \
  --headless --task "$PLAY" --checkpoint "$CKPT" --seed 42 --replicas 32 \
  --output "$OUT/amp.json" --states "$OUT/amp_walk.npz"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$SRC" python scripts/instinct_rl/eval_amp_loco.py \
  --headless --task Instinct-Unified-OmniLoco-G1-Play-v0 --checkpoint "$PPO_CKPT" \
  --seed 42 --replicas 32 --output "$OUT/ppo.json"
```

输出文件使用独占新建。两份报告先核对 `initial_state_sha256`、`push_delta_v_xy_world` 和副本数，再分别比较站稳、低速、前后左右、原地转向、组合指令、停走、急减速、左右 90° 转弯、受推恢复。关注摔倒率和完整回合数，避免只看幸存样本误差。多个种子应各用独立输出目录。JSON 的 `task_reward` 记录当前评测环境的奖励类与权重。`task_return` 不含风格项，且两条路线的计算公式不同，不能据此给新旧策略排名。跨路线比较应看相同的速度误差、摔倒率、足滑、动作变化、停车和恢复指标。

`--states` 可省略。采集文件只保留前进组成功轨迹中的支撑候选。按 `support` 区分左单支撑 1、右单支撑 2、双支撑 3。保留了环境相对位置、世界系 wxyz 姿态、质心与骨盆原点速度、角速度、关节状态与顺序、动作、指令、触地力、步号、副本和来源权重。以后用于过渡研究前，仍需核验落足与可靠性。本轮没有添加越障监督。

## 5. 后续教师接口

保留精确的 `model_*.pt`、`params/agent.yaml` 和 `params/env.yaml`。原 [Stage 2 Hist5](../../training_pipeline.md) 仍要求 623 维行走教师观测，不能直接传入 368 维 AMP 权重。评测通过只说明通用加载器能按相应宽度读取教师。

未来接入新路线 Stage 2 时，应使用相同的躯干前向扫描，或从同一坐标系、顺序和高度基准的未归一化全图中逐行提取前向列，再拼接原顺序的 96 维指令与本体并使用新教师的归一化器。当前没有改动 Baseline 的 Stage 2 至 5。
