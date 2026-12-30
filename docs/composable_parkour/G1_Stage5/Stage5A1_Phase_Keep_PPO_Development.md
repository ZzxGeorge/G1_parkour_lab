# Stage 5A.1 深度 PPO 与分阶段动作保持

2026-12-30 · 完成代码及 CPU 验证。真实策略的上下台保持率、感知鲁棒性及 2048 环境的显存占用待云端实测。

## 1. 独立入口与初始化

| 用途 | 设置 |
|---|---|
| 训练 | `Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-v0` |
| Play | `Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-Play-v0` |
| 日志 | `logs/instinct_rl/g1_composable_stage5a1_depth_ppo_6612d/` |
| 存档标识 | `stage5a1_version=1`。续训只接受 5A.1，首训排除 5A 与 5A.1 的 PPO 存档 |
| Python MuJoCo | `scripts/sim2sim/play_stage5a1.py`，省略模型时交互选择本版本的运行记录 |

从 Stage 4A 的 `model_7000.pt` 同时建立在线视觉策略与参数独立的冻结参考，保留原有 468 维归一化掩码。C.2 的 `model_3000.pt` 提供 Fusion 物理奖励表、AMP 判别器、统计、判别器优化器及动作库配置。新建 Critic、Critic RMS 和 PPO 优化器，累计迭代从 0 开始。前 300 轮仅优化 Critic，学习率 1e-4。此时仍采样动作并计算 AMP 分数。随后在线 Actor MLP、Depth CNN 和探索标准差一起更新，AMP 恢复训练。冻结参考及其 RMS 全程不更新，在线策略 RMS 也沿用 4A 并冻结。

继承[原版 5A](Stage5A_Depth_Robustness_PPO_Development.md) 的 6612 维 Actor、639 维特权 Critic、29 维动作、动作尺度 1.0、实时三轴指令、50 Hz 控制、30 Hz 相机、五帧本体与四帧深度。LOCO/UP/DOWN 为 40/30/30%，C.2 入口、高度、尺寸均固定 Level 2。保持 Motion Tracking、动作承诺、恢复与终止判据、奖励和指令采样。每轮 24 步、3 epochs、4 minibatches，PPO 学习率 1e-5，std 初始 0.05、下限 0.03。每 250 轮和训练结束保存。

## 2. 分阶段动作保持

原全局均值中，稀少的 CORE 或 FOLLOW 样本对梯度的贡献随出现频率降低。5A.1 使用动作执行前的决策状态进行互斥分类。触发 CORE 的动作及造成物理恢复的动作属于 CORE。下次决策进入对应方向的 FOLLOW。每拍只缓存参考策略的确定性动作均值、类别与权重，复用原有视觉 rollout。

| 阶段 | `agent.algorithm` 参数 | 5A.1 默认权重 | 5A 权重 |
|---|---|---:|---:|
| 普通 LOCO、站立 | `keep_loco` | 0.10 | 0.25 |
| 高速或前进转向 LOCO | `keep_fast_turn` | 0.05 | 0.15 |
| UP/DOWN APPROACH | `keep_approach` | 0.10 | 0.25 |
| UP CORE | `keep_up_core` | 0.50 | 0.50 |
| DOWN CORE | `keep_down_core` | 0.50 | 0.50 |
| UP FOLLOW | `keep_up_follow` | 0.10 | 0.25 |
| DOWN FOLLOW | `keep_down_follow` | 0.25 | 0.25 |

沿用 5A 的高速或组合转向判定，满足 `vx >= 1.0` 或 `vx >= 0.4 且 abs(wz) >= 0.35`。每个 minibatch 内第 i 个样本的误差为在线动作均值与冻结目标均值在 29 个关节上的 MSE。

```python
error = (actor_mean - reference_mean.detach()).square().mean(-1)
loss_k = (error * mask_k).sum() / mask_k.sum().clamp_min(1)
loss_keep = keep_coef * sum(weight_k * loss_k for k in phases)
```

空阶段贡献 0。默认 `keep_reduction=phase`、`keep_coef=1.0`，不除以权重和。PPO.update 负责乘一次总系数，梯度诊断和日志使用实际加权值。`keep_reduction=global` 将各阶段分母改成整个 minibatch 大小。仅切换该选项保留新版权重，便于隔离归一化方式的影响。

## 3. 随机化与诊断

- `env.sensors.curriculum_enabled=false env.sensors.fixed_alpha=1.0`。从预热首帧起，在线策略使用 5A 全强度深度与本体增强。保留真实安装外参、质量、质心和材质随机化，动静摩擦系数下限均为 0.2。参考侧使用原始 4A 的 1 cm 深度高斯噪声、1% 独立像素缺失和干净本体观测。两路共享采集、交付延迟、丢帧、历史时序和机器人状态。
- `env.push.enabled=false`。默认无外力、无豁免。手动打开后保留原 LOCO Push，实际施加后的 25 次决策单列为 push，权重 0，不占七组各自的分母。
- `Stage5A/keep/<阶段>/{samples,fraction,mse,weighted_loss}` 延续旧日志分组。阶段名与上表参数去掉 `keep_` 后一致。次数按每轮决策计，占比以全部决策为分母。MSE 按样本汇总，weighted_loss 取各次 minibatch 实际贡献的平均值。七项相加等于 `Loss/keep`。旧 `follow` 指标为两组汇总，勿重复相加。预热仅记录样本和误差，加权贡献为 0。
- `agent.algorithm.gradient_interval=50`。按正式 PPO 更新计数，在第 50、100、150… 次更新的首个 minibatch 复用计算图。默认第一次为总第 350 轮，对应零基 step 349。设置 0 关闭。分别用 `torch.autograd.grad` 提取裁剪后 policy surrogate 和加权 Keep 对 Actor、CNN 的梯度，排除 Critic、熵、std，保留正常反传。记录 `Gradient/{actor,cnn}/{ppo_norm,keep_norm,ratio,cosine}`。ratio 为 Keep 范数除以 PPO 范数加 1e-8，cosine 为点积除以两范数乘积加 1e-8。
- 优先对照 UP、DOWN 各自的恢复率、超时率和完整成功率。若恢复率下降，同时留意对应 CORE/FOLLOW 样本是否充足、动作误差是否增加、梯度余弦是否持续为负。单个 minibatch 的梯度仅供诊断，能力保持需用相同条件的回放或配对评测确认。

## 4. 云端执行

在同一个已激活 Isaac Lab 的 Bash 会话中准备变量和 IK 缓存。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main

TASK=Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-v0
PLAY=Instinct-Composable-Stage5A1-Depth-PPO-6612D-G1-Play-v0
INIT="$PWD/logs/instinct_rl/g1_composable_stage4a_depth_dagger_6612d/20261230_001403_Stage4A_6612D_d435i/model_7000.pt"
AMP="$PWD/logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt"
IK="$PWD/data/composable_parkour/v33b/climb58_up_ik.npz"
RUNS="$PWD/logs/instinct_rl/g1_composable_stage5a1_depth_ppo_6612d"
test -f "$IK" || python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
```

### 短跑验证

```bash
bash train.sh --task "$TASK" --headless --num_envs 32 --max_iterations 8 \
  --logger tensorboard --run_name smoke \
  --init_checkpoint "$INIT" --amp_source_checkpoint "$AMP" "env.v3.reference.ik_path=$IK" \
  agent.algorithm.critic_warmup_iterations=2 agent.algorithm.gradient_interval=2
```

第 1–2 轮检查 `Train/critic_warmup_active=1`、`Fusion/disc_updates=0`，第 3 轮开始检查 PPO、AMP 和 Keep。第 4、6、8 轮应出现梯度指标。全程检查 `Depth/alpha=1`、`Depth/timestamp_mismatches=0`、`Stage5A/push/count=0`。短跑不能判断真实成功率，也不能代表正式规模的显存需求。

### 正式首训

从指定 4A 和 C.2 重新初始化，沿用 3000 轮总预算，包含 300 轮预热。2048 环境下仅单份在线观测 rollout 约占 1.21 GiB，实际还需仿真、渲染、反传等显存。

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 --max_iterations 3000 \
  --logger wandb --log_project_name G1_Stage5A1 --run_name phase_keep \
  --init_checkpoint "$INIT" --amp_source_checkpoint "$AMP" "env.v3.reference.ik_path=$IK"
```

### 选择存档与同版本续训

```bash
ls -dt "$RUNS"/*/
read -r -p '输入 Stage 5A.1 model_N.pt 的完整路径 > ' MODEL
```

追加 500 轮。沿用冻结的原 4A 参考、优化器、两套归一化器、判别器和 AMP 经验池、任务状态、累计迭代及预热进度。重新创建物理回合。无需再传首训的两个模型。

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 --max_iterations 500 \
  --logger wandb --log_project_name G1_Stage5A1 \
  --resume --load_run "$(dirname "$MODEL")" --checkpoint "$(basename "$MODEL")" \
  "env.v3.reference.ik_path=$IK"
```

续训默认恢复存档。显式传入的 `env.push.*`、`env.sensors.*`、`env.depth_dr.*`、`agent.algorithm.keep_*`、`agent.algorithm.reference_obs_mode` 和 `agent.algorithm.gradient_interval` 优先于存档，包括显式传回默认值。算法二次加载时保留同一批覆盖项，下次存档写入实际生效值。重新打开噪声课程时按累计轮数确定强度。以下参数可附加到训练或续训命令末尾。

| 目的 | 参数 |
|---|---|
| 启用原 Push 与课程 | `env.push.enabled=true env.sensors.curriculum_enabled=true` |
| 恢复默认随机化与 Push 设置 | `env.push.enabled=false env.sensors.curriculum_enabled=false env.sensors.fixed_alpha=1.0` |
| 调整总体和下台恢复约束 | `agent.algorithm.keep_coef=0.8 agent.algorithm.keep_down_follow=0.3` |
| 复现 5A 的 Keep 计算和权重 | `agent.algorithm.keep_reduction=global agent.algorithm.keep_coef=1.0 agent.algorithm.keep_loco=0.25 agent.algorithm.keep_fast_turn=0.15 agent.algorithm.keep_approach=0.25 agent.algorithm.keep_up_follow=0.25 agent.algorithm.keep_down_follow=0.25`，两项 CORE 保持 0.5 |
| 关闭 Keep 和相关诊断 | `agent.algorithm.keep_enabled=false` |

### 纯策略回放与导出

```bash
bash play.sh --task "$PLAY" --checkpoint "$MODEL" --num_envs 1 --play_group up --show_depth_camera
python scripts/sim2sim/play_stage5a1.py --checkpoint "$MODEL" --spawn ground --speed 0.8 --show-depth-camera
python scripts/sim2sim/play_stage5a1.py --checkpoint "$MODEL" --spawn platform --speed 0.8 --show-depth-camera
bash play.sh --task "$PLAY" --checkpoint "$MODEL" --exportonnx
```

Isaac Play 支持 `loco`、`up`、`down`、`all`。MuJoCo 用 W/S、A/D、Q/E 控制，空格停车，G/T 切换地面与台面，R 复位。ONNX 输出到存档旁的 `exported/model_N.onnx` 和同名 JSON。全部使用在线视觉策略及其 RMS。

## 5. 验证与代码位置

- 新增 7 项 CPU 测试通过。涵盖七组分类、稀有与空阶段、全局均值、冻结参考、预热后 Actor/CNN 更新、总系数、探针频率及梯度一致性、跨版本隔离、两次配置恢复、任务注册、Sim2Sim 加载器和 ONNX 导出。原版 5A 的 17 项回归测试通过。
- 使用合成权重、原生视觉网络与真实 Fusion 数据。CPU 测试中 ONNX Runtime 与 PyTorch 最大动作绝对误差约 1.27e-7。另用本地 Isaac Lab 配置工具和模拟环境接口核对实际 Agent，8 环境、24 步，6612/639 维，预热切换与恢复成功。没有启动 Isaac Sim、MuJoCo 或云端训练。
- 算法位于 `algorithms/composable_depth_stage5a1_ppo.py`，梯度诊断和配置恢复位于 `composable_parkour/stage5a1_gradients.py`、`stage5a_checkpoint.py`。沿用 5A 环境、传感器、存储、冻结参考及 AMP。独立环境与 Agent 配置为 `g1/composable_depth_stage5a1_cfg.py` 和 `g1/agents/instinct_rl_composable_depth_stage5a1_cfg.py`，通过 `g1/__init__.py` 注册。脚本入口沿用 `scripts/instinct_rl/train.py`、`play.py`，另增 `scripts/sim2sim/play_stage5a1.py`。

```bash
PYTHONPATH="$PWD/source/instinct_rl:$PWD:$PWD/scripts/tests" python -m unittest -v \
  scripts.tests.test_stage5a1_ppo scripts.tests.test_stage5a1_gradients scripts.tests.test_stage5a1_entry \
  scripts.tests.test_stage5a_ppo scripts.tests.test_stage5a_sensors scripts.tests.test_stage5a_env scripts.tests.test_stage5a_entry
```
