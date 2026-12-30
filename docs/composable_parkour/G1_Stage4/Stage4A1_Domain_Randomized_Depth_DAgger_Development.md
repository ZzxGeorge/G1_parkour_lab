# Stage 4A.1 · Domain Randomized Depth DAgger

2026-12-30。独立保留 [Stage 4A](Stage4A_Climb58_Depth_DAgger_Development.md)、[Stage 5A](../G1_Stage5/Stage5A_Depth_Robustness_PPO_Development.md) 和 [Stage 5A.1](../G1_Stage5/Stage5A1_Phase_Keep_PPO_Development.md)。本地已完成 CPU 测试，运动效果、显存及吞吐量待云端验证。

## 1. 实验设计

本实验从 4A 的 7000 轮视觉策略继续蒸馏。学生在带噪感知下自主控制，冻结的 C.2 高程图教师在学生实际到达的状态上产生动作标签。目标是检验这种监督方式能否在抗干扰训练中保留连续越障能力。

| 项目 | 4A | 4A.1 | 5A.1 |
|---|---|---|---|
| 初始视觉策略 | 随机初始化 | 4A 第 7000 轮 | 4A 第 7000 轮 |
| 监督来源 | C.2 高程图教师 | C.2 高程图教师 | 环境奖励、AMP 与冻结 4A 动作参考 |
| 优化目标 | 全样本 MSE | 全样本 MSE | PPO 与分阶段 Keep |
| 控制 | 接管率从 1 降至 0 | 从第一步起学生确定性控制，持续标注 | 含探索的在线策略 |
| 视觉侧 Policy RMS | 更新 | 冻结 | 冻结 |
| 感知 | 基础深度噪声与异步交付 | 满强度深度、本体与安装误差 | 同等满强度，额外有弱噪声参考视图 |
| 静、动摩擦下限 | 0.4 | 0.4 | 0.2 |
| 学习率 | 3e-4 | 固定 3e-5 | 预热后 1e-5 |
| 并行环境默认值 | 128 | 2048 | 2048 |
| 训练预算 | 实际 7000 轮 | 追加实验 2000 轮，从 0 计数 | 默认 3000 轮，含 300 轮预热 |

4A.1 的默认摩擦下限按要求沿用教师配置。比较 4A.1 与 5A.1 时应报告这一差异。两个版本的优化目标、控制采样和训练预算也不同，比较结果无法单独归因于某一种损失函数。

### 观测与环境

- 教师读取 527 维真实相对高程图、3 维实时指令和 465 维按项展开的五帧干净本体与动作历史，共 995 维。仅加载 C.2 的 Actor 与 RMS，保持冻结。传感器误差只作用于学生，变化后的动力学与真实机器人状态由两者共享。
- 学生输入为指令 3、五帧重力 15、角速度 15、相对关节角 145、关节速度 145、实发动作 145、四帧深度 6144，共 6612 维。RMS 仅作用于前 468 维。仅四个本体测量项按新样本各加入 ±0.05、±0.20、±0.01、±1.5 的均匀噪声。两侧独立维护历史。4A 原先对全部 468 维的相等检查改为仅核对指令和实发动作历史。
- D435i 挂载于 torso，使用原内参、光轴 Z 投影与 remap，范围 0.3–3 m。启动时按环境随机扰动安装位置各 ±2 mm，roll/pitch/yaw 分别 ±0.3°/0.5°/0.3°。复用 5A.1 的有效像素规则、1–3 cm 距离相关高斯噪声、1% 像素缺失、30% 边缘缺失、0.5% 2×3 块缺失、50% 高斯模糊及 0.2% 异常帧。默认 `env.sensors.curriculum_enabled=false`、`env.sensors.fixed_alpha=1.0`。
- 每次只渲染一次，保存一条图像队列和一套历史。200 Hz 物理、50 Hz 控制、30 Hz 相机，交付延迟 0–40 ms、抖动 ±5 ms、丢帧率 1%。按控制步取 [12, 6, 2, 0] 四张 32×48 图像。局部复位仅清理对应行，切换指令或技能不清空历史。
- LOCO/UP/DOWN 为 40/30/30%，地面/台面/边缘为 50/25/25%，自然/近处/参考起点为 85/5/10%。入口、高度和尺寸固定 Level 2。UP 0.47–0.66 m 使用支撑 IK，DOWN 0.45–0.70 m 使用线性修正。保留 16 个实体尺寸槽、短台处理、三轴指令、CORE 改令、动作承诺、恢复和终止条件。
- 机器人静摩擦 0.4–1.3、动摩擦 0.4–1.1，限制动摩擦不高于静摩擦，恢复系数 0–0.5。沿用质量和质心随机化。关闭周期 Push 和动作阶段额外外力。

### 训练与续训

保留 4A 的在线 DAgger 标注、采样、存储和优化循环。训练网络仅构造原深度 CNN 和 Actor MLP，保持原权重名与导出布局。无 Critic、探索分布、PPO 目标、AMP、跟踪奖励、Keep、技能 BC 或成功动作回放。参考动作仅服务环境逻辑。每个 minibatch 计算 `mean((student_mean - teacher_mean.detach()) ** 2)`，对所有决策和 29 个关节取平均。七阶段标签只进入日志。

每轮 24 步、4 epochs、4 minibatches、Adam、梯度范数上限 1。每 250 轮及末轮存档。默认 `agent.algorithm.teacher_takeover_probability=0.0`。可在新实验中设置固定概率，例如 `agent.algorithm.teacher_takeover_probability=0.1`，逐环境决定是否执行教师动作。始终保留全部标签。

首次启动只从 4A 读取 CNN、Actor、RMS 和相机定义。续训要求独立的 `stage4a1_version=1` 标记，恢复网络、RMS、Adam、训练轮次、接管设置、传感器配置、任务分布与统计窗口。原始 4A 文件只在首训需要。续训仍需同一 C.2 教师和 IK 缓存，允许路径变更，校验教师 Actor/RMS 和缓存内容。仿真世界重新建立，重新采样安装外参、动力学和各环境的初始状态。

## 2. 云端命令

在激活 Isaac Lab 的同一个 Bash 终端中执行。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main

TASK=Instinct-Composable-Stage4A1-Depth-DAgger-6612D-G1-v0
PLAY=Instinct-Composable-Stage4A1-Depth-DAgger-6612D-G1-Play-v0
TEACHER="$PWD/logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt"
INIT="$PWD/logs/instinct_rl/g1_composable_stage4a_depth_dagger_6612d/20261230_001403_Stage4A_6612D_d435i/model_7000.pt"
IK="$PWD/data/composable_parkour/v33b/climb58_up_ik.npz"
RUNS="$PWD/logs/instinct_rl/g1_composable_stage4a1_depth_dagger_6612d"
test -f "$IK" || python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
```

### 可选短跑

```bash
bash train.sh --task "$TASK" --headless --num_envs 32 --max_iterations 8 \
  --logger tensorboard --run_name smoke \
  --teacher_checkpoint "$TEACHER" --init_checkpoint "$INIT" "env.v3.reference.ik_path=$IK"
```

确认 `Distill/rollin_rate=0`、`Distill/depth_alpha=1`、`Loss/distillation_loss` 有限。短跑可能还没有完成翻越回合或完整统计窗口。

### 正式首训

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 --max_iterations 2000 \
  --logger wandb --log_project_name G1_Stage4A1 --run_name d435i_dr \
  --teacher_checkpoint "$TEACHER" --init_checkpoint "$INIT" "env.v3.reference.ik_path=$IK"
```

### 选择存档并续训

```bash
ls -dt "$RUNS"/*/
read -r -p '输入 Stage 4A.1 model_N.pt 的完整路径 > ' MODEL
```

追加 500 轮时使用下列命令。仅回放或导出时跳过此步。

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 --max_iterations 500 \
  --logger wandb --log_project_name G1_Stage4A1 \
  --resume --load_run "$(dirname "$MODEL")" --checkpoint "$(basename "$MODEL")" \
  --teacher_checkpoint "$TEACHER" "env.v3.reference.ik_path=$IK"
```

### Play、ONNX 与 Python MuJoCo

```bash
bash play.sh --task "$PLAY" --checkpoint "$MODEL" --num_envs 1 --play_group up --show_depth_camera
bash play.sh --task "$PLAY" --checkpoint "$MODEL" --exportonnx
python scripts/sim2sim/play_stage4a1.py --checkpoint "$MODEL" --spawn ground --speed 0.8 --show-depth-camera
python scripts/sim2sim/play_stage4a1.py --checkpoint "$MODEL" --spawn platform --speed 0.8 --show-depth-camera
```

Isaac Play 的 `--play_group` 支持 `loco`、`up`、`down`、`all`。ONNX 和同名 JSON 位于模型目录下的 `exported/`，输入 `obs[N,6612]`，输出 `actions[N,29]`。归一化已包含在模型内。MuJoCo 可直接加载原生 .pt，省略 `--checkpoint` 时从 4A.1 日志目录选择。W/S 前后、A/D 侧移、Q/E 转向、空格停车、R 复位、G/T 切换地面和台面。

### 三版统一评测

```bash
read -r -p '输入对照组 Stage 5A.1 model_N.pt 的完整路径 > ' PPO
for version in stage4a stage4a1 stage5a1; do
  case "$version" in
    stage4a)  CKPT="$INIT" ;;
    stage4a1) CKPT="$MODEL" ;;
    stage5a1) CKPT="$PPO" ;;
  esac
  python scripts/sim2sim/eval_stage4a.py --checkpoint "$CKPT" \
    --trials 20 --seed 42 --workers 8 --output-dir "logs/generalization_eval/depth_compare/$version"
done
```

三版都作为独立视觉学生。评测脚本的 `--teacher_checkpoint` 专用于 995D 高程图教师。对照各目录的 `plan.json`、`summary.md` 和逐试次结果。默认标称相机、干净图像、20 ms 固定延迟，衡量原有能力保持。若要证明对训练噪声的鲁棒性，需另在相同退化条件下比较三版。

## 3. 日志与检查

- 原 4A 各组动作误差、接管率、相机图像年龄、不同帧数与远端像素率继续保留。另有 `Distill/depth_alpha`、`Distill/depth_actor_invalid_fraction`。
- `Distill/phase/{loco,fast_turn,approach,up_core,down_core,up_follow,down_follow}/{samples,fraction,mse}` 使用动作执行前的实际指令和阶段。产生恢复事件的决策仍归入 CORE。普通与高速转向沿用 5A.1 分类。
- `Distill/{up,down}/{recovery_rate,success_rate,timeout_rate,core_timeout_rate,fall_rate,last_window_success}`。恢复、成功和超时以已结束且需要越障的回合为分母。超时包含普通超时和 CORE 超时。摔倒沿用原 4A 全部已结束回合的口径。每个方向各自按 256 次需要越障的 NATURAL 尝试形成一个窗口。结合 `windows`、`window_attempts` 判读首次窗口前的 0 值。
- 新增 9 项 CPU 测试通过，另有 18 项回归检查通过。覆盖原 4A 蒸馏和场景、5A 传感器、旧任务注册、评测、观测隔离、七阶段、窗口、在线监督、接管、参数迁移与续训。相同种子下的 20 个控制步、12 次相机采集含局部复位，单路图像和时间戳与 5A.1 在线分支逐元素一致。
- 使用本地 Isaac Lab 配置工具和模拟环境接口运行 8 环境 × 24 步的原生网络 CPU 检查。合成权重下，学生执行率 100%，更新前对齐原 4A，更新后 CNN 和 MLP 均变化，教师和学生 RMS 保持冻结，恢复后学习率为 3e-5。合成模型 ONNX 相对 PyTorch 最大动作绝对误差约 1.94e-7。未运行真实 Isaac Sim、MuJoCo 或正式训练。2048 环境的实际显存和训练效果待测。

## 4. 文件

| 位置 | 新增或修改 |
|---|---|
| `scripts/instinct_rl/` | `train.py`、`play.py` |
| `scripts/sim2sim/` | 新增 `play_stage4a1.py`，沿用 `eval_stage4a.py` |
| `source/instinct_rl/instinct_rl/algorithms/` | 新增 `composable_depth_stage4a1_dagger.py`，修改 `__init__.py` |
| `source/instinct_rl/instinct_rl/composable_parkour/` | 新增 `depth_stage4a1.py` 和 `stage4a1_metrics.py`，修改 `depth_stage4a.py` |
| `source/instinct_rl/instinct_rl/runners/` | `on_policy_runner.py` 接入首训加载与同版本续训 |
| `source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/` | 新增 `composable_depth_stage4a1_cfg.py` 与 `agents/instinct_rl_composable_depth_stage4a1_cfg.py`，修改 `__init__.py`、`composable_depth_stage4a_cfg.py`、`stage5a_sensors.py` |
| `scripts/tests/` | 新增 `test_stage4a1_dagger.py`、`test_stage4a1_entry.py`、`test_stage4a1_metrics.py`、`test_stage4a1_sensors.py` |

复现新增 CPU 测试需要 PyTorch、NumPy、PyYAML、ONNX 等项目依赖。

```bash
PYTHONPATH="$PWD/source/instinct_rl:$PWD:$PWD/scripts/tests" python -m unittest -v \
  scripts.tests.test_stage4a1_dagger scripts.tests.test_stage4a1_sensors \
  scripts.tests.test_stage4a1_metrics scripts.tests.test_stage4a1_entry
```
