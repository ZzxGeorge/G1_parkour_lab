# G1 翻越训练指南

主线从两位独立教师开始。先把行走和翻越蒸馏到同一个高程图学生，再用 PPO 训练它连续完成接近、翻越和离开。接着以这份统一策略为教师，把感知输入换成深度图，最后用 PPO 微调深度策略。

## 先选对观测版本

本指南使用 **高程图 Hist5 → 深度图 NoHist**。下表列的是策略接收的原始观测维度，所有阶段均输出 29 维动作。

| 阶段 | 策略 | 观测维度 | 下游用途 |
| --- | --- | --- | --- |
| 1A | OmniLoco | 623 | 阶段 2 的行走教师 |
| 1B | Climb58 tracking | 448 | 阶段 2 的翻越教师 |
| 2 | 高程图 DAgger Hist5 | 3115 | 初始化阶段 3 |
| 3 | 高程图 Masked Transition PPO Hist5 | 3115 | 阶段 4 的冻结教师 |
| 4 | 深度图 DAgger NoHist | 6240 | 初始化阶段 5 |
| 5 | 深度图 Masked Transition PPO NoHist | 6240 | 回放、导出和部署验证 |

- 高程图 Hist5 把 527 维高程扫描和 96 维指令及本体观测按观测项分别堆叠 5 帧。阶段 4 的教师固定要求 3115 维，即使深度学生只看一帧本体状态。
- 深度图 NoHist 使用 96 维当前指令及本体观测，**仍然保留 4 帧深度图**，合计 `96 + 4 × 32 × 48 = 6240` 维。任务名中省略 `-Hist5`。
- 若需要深度图 Hist5，阶段 4、5 的训练与回放任务都要把 `-G1-` 替换为 `-Hist5-G1-`，实验目录名增加 `_hist5` 后缀。输入变为 `480 + 6144 = 6624` 维。两种深度策略不能混用 checkpoint。

## 启动前

在装好 Isaac Lab 和项目依赖的 Linux 环境中，从仓库根目录运行 Bash。下文的 `RUNS` 需要在每个新终端重新设置。各阶段完成后，把示例中的 `<…>` 换成实际运行目录名，按回放效果选择对应的 `model_*.pt`。环境数、轮数和示例权重编号都可以调整。

阶段 3 至 5 的示例显式写出默认比例 `--loco_env_fraction 0.50`，新训练可省略该参数。复现实验时可参考[已导出模型的训练记录](../README.md#已导出模型的训练记录)选择上游权重。

```bash
RUNS="$PWD/logs/instinct_rl"
```

默认每次训练写入 `$RUNS/<experiment_name>/<时间戳及运行名>/`。跨机器复制时保留以下相对位置，尤其要保留生成权重时的原始配置。

```text
<运行目录>/
├── model_XXXXX.pt
└── params/
    ├── agent.yaml
    └── env.yaml
```

第一次运行可先将每条训练命令的规模改为 `--num_envs 32 --max_iterations 20`，检查环境构建、观测维度、训练更新和存盘。阶段 5 的前 500 轮只预热 critic，20 轮只能覆盖预热路径。

## 阶段 1　训练两个教师

两条命令各自从头训练，互相独立。Climb58 使用 [动作选择文件](../source/instinctlab/instinctlab/tasks/shadowing/beyondmimic/config/g1/motions/parkour/climb_58/climb_58_clip_02_motion_selection.yaml) 指定的 `climb_58_clip_02_retargeted.npz`，从动作数据读取箱体姿态和尺寸。

```bash
bash train.sh --task Instinct-Unified-OmniLoco-G1-v0 \
  --headless --num_envs 4096 --max_iterations 20500

bash train.sh --task Instinct-Perceptive-Parkour-Climb58-G1-v0 \
  --headless --num_envs 4096 --max_iterations 20000
```

## 阶段 2　双教师 DAgger → 高程图学生

在同一批并行环境中，行走和翻越各占一半。每位教师使用自己的观测和归一化器，学生学习两者的动作。`STAGE2_STUDENT_INIT_CHECKPOINT` 只适用于单帧高程图学生，运行 Hist5 时需清除。

```bash
export STAGE2_LOCO_CHECKPOINT="$RUNS/g1_unified_omni_loco/<行走教师目录>/model_20500.pt"
export STAGE2_CLIMB58_CHECKPOINT="$RUNS/g1_parkour_climb58_clip02_shadowing/<翻越教师目录>/model_20000.pt"
unset STAGE2_STUDENT_INIT_CHECKPOINT

bash train.sh --task Instinct-Unified-Height-Dagger-Hist5-G1-v0 \
  --headless --num_envs 4096 --max_iterations 10000
```

启动时会校验两份权重旁的 `params/agent.yaml`，并检查 Climb58 的 `params/env.yaml` 是否指向 `climb_58_clip_02_motion_selection.yaml`。两次 DAgger 都默认在前 2000 轮将执行教师动作的概率从 1 逐渐降至 0。阶段 2 可添加 `--stage2_focus_weight_2x`，将动作进度 74% 到 80% 的模仿损失权重提高到 2 倍。

## 阶段 3　统一高程图 PPO

切换距离、各阶段重置概率及终止条件见[统一 PPO 的距离切换和奖励](masked_transition.md)。

```bash
HEIGHT_STUDENT="$RUNS/g1_unified_height_dagger_hist5/<高程蒸馏目录>/model_10000.pt"

bash train.sh --task Instinct-Masked-Transition-PPO-Hist5-G1-v0 \
  --init_checkpoint "$HEIGHT_STUDENT" --loco_env_fraction 0.50 \
  --headless --num_envs 4096 --max_iterations 30000
```

这里使用 **Masked Transition** 任务。阶段 3、4、5 共享两类环境，默认 Loco 和 Transition 各占 50%。`--loco_env_fraction` 必须大于 0 且小于 1，并行环境至少 2 个。偶数个环境可精确平分。

- Loco 采样速度指令，包含零指令站立。Transition 的速度指令固定为 `[1, 0, 0]`。
- Transition 按机器人根节点到箱体前侧的有符号距离单向切换 `loco → climb → loco`。入口、出口分别取 NPZ 动作进度 12% 与末帧的根节点位置。进入 climb 后参考时钟按控制时间前进。若直接从翻越中段重置，则从采样到的参考时刻开始。
- 默认按 40% 接近、40% 翻越、20% 离开分配 Transition 重置。目标在 NPZ 末帧位置沿前进方向再延伸 2 m。进入 0.3 m 目标半径且满足落地条件时，本回合成功结束。

## 阶段 4　高程图教师 → 深度图 DAgger

```bash
HEIGHT_TEACHER="$RUNS/g1_masked_transition_ppo_hist5/<高程PPO目录>/model_30000.pt"

bash train.sh --task Instinct-Unified-Depth-Dagger-G1-v0 \
  --teacher_checkpoint "$HEIGHT_TEACHER" --loco_env_fraction 0.50 \
  --headless --num_envs 128 --max_iterations 10000
```

`--teacher_checkpoint` 需要阶段 3 的 PPO 权重及其策略归一化统计。教师继续读取高程扫描。学生用 CNN 编码深度图，再和指令及本体观测拼接。深度任务会自动开启相机，建议从较小的环境数开始测显存和吞吐量。

## 阶段 5　统一深度图 PPO

训练细节见[动作保持与 critic 预热](action_keep.md)和[深度相机及域随机化](d435i_camera.md)。

```bash
DEPTH_STUDENT="$RUNS/g1_unified_depth_dagger/<深度蒸馏目录>/model_10000.pt"

bash train.sh --task Instinct-Masked-Transition-Depth-PPO-G1-v0 \
  --init_checkpoint "$DEPTH_STUDENT" --loco_env_fraction 0.50 \
  --headless --num_envs 128 --max_iterations 30000
```

阶段 3 和 5 的 `--init_checkpoint` 从 DAgger 迁移 actor、已有的编码器和策略归一化统计，重新初始化 critic、优化器和探索标准差，训练中冻结策略归一化统计。

1. 阶段 5 的前 500 轮冻结 actor 和深度编码器，**仅更新 critic**。随后进入自适应学习率 PPO。
2. **动作保持约束**使用阶段 4 的冻结策略，作用于 climb 内的动作，当前前、后段权重均为 1。loco 范围的动作保持权重为 0。
3. **深度随机化**在基础噪声上增加距离相关噪声、边缘和成片丢点、模糊及异常帧。可在训练命令末尾追加 `env.depth_dr.enabled=false` 做对照实验，基础噪声和采样时序仍然保留。

## 回放与导出

将训练任务名末尾的 `-G1-v0` 换成 `-G1-Play-v0`。`--load_run` 传入运行目录，`--checkpoint` 传入该目录内的文件名。回放 DAgger 学生时无需教师权重。以下命令可以直接对比阶段 4 和阶段 5。

```bash
DEPTH_RUN="$RUNS/g1_masked_transition_depth_ppo/<深度PPO目录>"
DEPTH_MODEL="model_30000.pt"

bash play.sh --task Instinct-Unified-Depth-Dagger-G1-Play-v0 \
  --load_run "$(dirname "$DEPTH_STUDENT")" --checkpoint "$(basename "$DEPTH_STUDENT")" \
  --num_envs 2

bash play.sh --task Instinct-Masked-Transition-Depth-PPO-G1-Play-v0 \
  --load_run "$DEPTH_RUN" --checkpoint "$DEPTH_MODEL" --num_envs 2
```

带窗口回放时，两个环境分别展示 Loco 和 Transition，开启深度图预览与参考骨架。蓝色球体表示 Loco，绿色圆锥和橙色方块分别表示 Transition 中的 loco 和 climb。Play 关闭策略观测噪声及推扰，Transition 从箱前开始。建议同时检查零指令站立、上箱跟踪、箱顶起身和下箱落地。

在安装 ONNX 导出依赖后，用同一条 Play 命令追加 `--headless --exportonnx`。脚本取一份观测导出并退出。

```bash
bash play.sh --task Instinct-Masked-Transition-Depth-PPO-G1-Play-v0 \
  --load_run "$DEPTH_RUN" --checkpoint "$DEPTH_MODEL" \
  --num_envs 2 --headless --exportonnx
```

导出位置固定为 `$DEPTH_RUN/exported/`。同一个运行目录导出多个 checkpoint 时，请先将旧版本单独归档。交付时保留下表中的三个文件及运行目录下的 `params/`。

| 文件 | NoHist 部署接口 |
| --- | --- |
| `0-depth.onnx` | 深度编码器，`1 × 4 × 32 × 48 → 1 × 64` |
| `policy_normalizer.npz` | 对 `normalize_mask` 选中的前 96 维计算 `(x - mean) / (std + eps)`，深度像素跳过经验归一化 |
| `actor.onnx` | 按顺序拼接归一化后的 96 维和 64 维深度特征，`1 × 160 → 1 × 29` |

用米制光轴深度，保留 0.3 至 3.0 m 的有效值，无效像素置为 3.0 m，再线性映射到 `[0, 1]`。相机以 30 Hz 采集，控制以 50 Hz 更新，连续控制步可以使用相同图像。训练内参和延迟的默认值为模拟假设。部署前应核对设备标定，用同一组观测比对 PyTorch 和 ONNX 输出，确认四帧历史、归一化、关节顺序和动作缩放一致。

## 续训

继续同一阶段用 `--resume`，它会恢复已有训练状态，在新目录记录后续结果。`--max_iterations` 指本次额外训练轮数。以下示例在阶段 5 已有 checkpoint 上再训练 1000 轮。

```bash
bash train.sh --task Instinct-Masked-Transition-Depth-PPO-G1-v0 \
  --resume --load_run "$DEPTH_RUN" --checkpoint "$DEPTH_MODEL" \
  --loco_env_fraction 0.50 --headless --num_envs 128 --max_iterations 1000
```

- `--resume` 和 `--init_checkpoint` 互斥。阶段 2 续训仍需两位教师的环境变量，阶段 4 续训仍需 `--teacher_checkpoint`。
- 阶段 5 的 checkpoint 会记录 critic 预热进度和冻结的 DAgger 参考策略。旧 PPO 权重若缺少 `action_keep_reference`，继续启用动作保持会失败。可以从阶段 4 重新初始化，或在明确要关闭动作保持的续训实验中使用 `agent.algorithm.action_keep_coef=0.0`。

## 开发入口

| 阶段 | 环境及观测定义 | 算法及训练配置 |
| --- | --- | --- |
| 1A | [OmniLoco](../source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_env_cfg.py) | [行走 PPO](../source/instinctlab/instinctlab/tasks/locomotion/config/g1/agents/omni_loco_ppo_cfg.py) |
| 1B | [Climb58](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/perceptive_parkour_cfg.py) · [跟踪观测](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/perceptive_vault_cfg.py) | [跟踪 PPO](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_parkour_cfg.py) |
| 2 | [教师路由和高程图](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/unified_height_dagger_cfg.py) | [高程图 DAgger](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_unified_height_dagger_cfg.py) |
| 3 | [奖励和重置参数](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_ppo_cfg.py) · [距离切换和参考时钟](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_utils.py) | [高程图 PPO](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_masked_transition_ppo_cfg.py) |
| 4 | [深度观测](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/unified_depth_dagger_cfg.py) · [相机](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/d435i_camera.py) · [投影及预处理](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/depth_distillation_utils.py) | [深度图 DAgger](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_unified_depth_dagger_cfg.py) |
| 5 | [深度随机化和动作保持分段](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_depth_ppo_cfg.py) | [深度图 PPO](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_masked_transition_depth_ppo_cfg.py) |

新增实验时，可在现有环境和训练配置基础上派生新类，在 [行走任务注册](../source/instinctlab/instinctlab/tasks/locomotion/config/g1/__init__.py) 或 [翻越及统一任务注册](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/__init__.py) 中成对注册训练与 Play 任务，并给新实验分配独立的 `experiment_name`。改变观测字段、顺序或历史长度时，同时更新学生观测定义、教师维度检查、归一化范围与导出端输入。

算法实现见 [多教师 DAgger](../source/instinct_rl/instinct_rl/algorithms/heterogeneous_dagger.py)、[critic 预热](../source/instinct_rl/instinct_rl/algorithms/critic_warmup_ppo.py) 和 [动作保持 PPO](../source/instinct_rl/instinct_rl/algorithms/action_keep_ppo.py)。参数传递和 checkpoint 加载见 [训练入口](../scripts/instinct_rl/train.py)、[回放入口](../scripts/instinct_rl/play.py) 与 [Runner](../source/instinct_rl/instinct_rl/runners/on_policy_runner.py)。
