# Stage 5A · Climb58 深度视觉策略鲁棒性 PPO 微调

开发日期为 2026-12-30。**开发与 CPU 验证完成，尚未运行真实权重的 Isaac Sim 训练或 MuJoCo 评测。** 本阶段的目标是在保留 4A 行走、上下台和连续通过能力的同时，提高对深度退化、感知误差和外力的适应性。

## 1. 训练与部署边界

| 用途 | 接口 |
|---|---|
| 训练 | `Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-v0` |
| 独立回放 | `Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-Play-v0` |
| 实验目录 | `logs/instinct_rl/g1_composable_stage5a_depth_ppo_6612d/` |
| 初始化 | `--init_checkpoint` 指定 Stage 4A 的 `model_7000.pt`。由 `--amp_source_checkpoint` 单独指定 C.2 的 `model_3000.pt` |
| 续训 | 使用 5A 自身的 `--resume --load_run ... --checkpoint ...`。迭代参数表示追加轮数 |
| 推理与导出 | 复用 4A 的 `load_student` 和 `export_student_onnx`。只提取在线 Actor、CNN、冻结 RMS 和标称部署元数据 |

5A 训练沿用 C.2 的实体平台、接触锁存、指令生成、动作承诺、CORE 时钟、恢复与失败事件、奖励及分组优势归一化。环境的终止管理器每步执行一次物理事件推进，奖励管理器读取已结算的单步奖励。AMP 在 PPO 端按原有效窗口门控叠加一次风格奖励。4A 的蒸馏环境继续用于纯视觉 Play。

### 首训与断点

- 在 `gym.make` 前解析 4A 的 `stage4a.obs_schema`、标定与时间参数，绑定 IK 文件及摘要，启用 Fusion 行走奖励并恢复 C.2 的 `fusion_contract.rewards`。AMP 来源依次考虑显式参数、4A 内记录的教师路径和仓库默认 C.2 路径。显式路径无效时直接报告，避免误用其他模型。
- Storage 创建后，从 4A 读取 CNN、Actor 和 policy RMS。另建一份参数独立的冻结参考，推理接收未归一化的弱噪声观测，内部只做一次 RMS。加载 C.2 的判别器、统计量、可用的判别器优化器及 AMP 采样配置，校验动作库指纹。保留 `G1_FUSION_MANIFEST` 覆盖能力。
- 迭代从 0 开始。Critic、Critic RMS、PPO Adam 和探索标准差重新建立。没有 DAgger 接管、Fusion Walk BC、Stage 2 技能 BC 或成功动作回放。AMP 仍维护自己的四帧经验池。
- `stage5a_version=1` 存档保留在线网络和 std、两套在线归一化状态、冻结参考与其 RMS、PPO 及判别器优化器、AMP 合约与已占用的经验池窗口及游标、任务统计、课程及预热进度、训练配置、标称相机元数据和源路径。续训在首次 reset 前恢复课程强度，按已完成轮数衔接，保留原始冻结参考。无需重新读取 4A 或 C.2 源文件。仍需相同的 Fusion 数据和 UP IK 缓存，允许通过路径覆盖迁移相同内容的缓存。
- 续训会开启新的仿真回合。每次启动重新采样安装外参、动力学与采集相位，不保存上一进程的物理世界、待交付图像或 Push 计时。一次运行内的局部 reset 保持安装外参不变。

## 2. 观测、奖励和超参数

两路共享机器人、实时三轴指令、实发动作历史、相机位姿和一次 RTX 渲染。光轴 Z 经原始投影和 remap 后分流，共用标准高斯随机数和 1% 独立缺失掩码。两张图堆成 `[N,2,32,48]` 后共用交付队列，按控制步写入两份 13 拍历史。局部复位清除对应行的旧队列，首帧直接交付并填满历史。换令、进入 CORE、恢复和跨 rollout 均保留历史。

| 项目 | 默认值 |
|---|---|
| Actor 与冻结参考 | 当前速度 3，五帧重力 15、角速度 15、相对关节角 145、关节速度 145、上一动作 145，四帧深度 6144。共 6612，逐项从旧到新 |
| Actor 网络 | 仅前 468 维归一化，深度 CNN 通道 16/32/64，输出 64。ELU MLP 为 532 → 256 → 128 → 128 → 29。动作尺度 1.0，沿用 Rev10 默认关节角与 PD |
| Critic | C.2 干净的 527 维高程图、96 维单帧行走信号和 16 维特权状态，共 639 维。独立 RMS，MLP 为 639 → 256 → 128 → 128 → 1 |
| 时序 | 物理 200 Hz、相机 30 Hz、控制 50 Hz，抽取 [12, 6, 2, 0] 拍。启动相位随机，每回合延迟 0–40 ms，每帧抖动 ±5 ms，1% 不交付 |
| 任务 | LOCO/UP/DOWN 为 40/30/30%，LOCO 内 Ground/Platform/Edge 为 50/25/25%。入口、高度和尺寸固定 Level 2，NATURAL/NEAR/REF 为 85/5/10% |
| 平台 | UP 0.47–0.66 m 使用支撑 IK，DOWN 0.45–0.70 m 使用支撑面线性修正。原高、全区间、低端和高端占 30/50/10/10%。沿用 16 个实体尺寸槽，标准、仅变长、仅变宽、双轴变化占 10/15/15/60% |
| 任务奖励 | 沿用 C.2 行走物理奖励、AMP、A.1 直行偏航约束。有效 CORE 跟踪为 `dt × 1.5 × ref.score`，保留动作变化、关节限位、功率正则。恢复 +1，失败 −1，不新增 Push 奖励 |
| 训练 | 128 环境，显存不足改 64。24 步，3 epochs，4 minibatches，Adam。300 轮仅更新 Critic 和其 RMS，学习率 1e-4，Actor、CNN、std 与 AMP 判别器冻结，保持策略采样 |
| 正式 PPO | 固定 1e-5，γ 0.99，λ 0.95，clip 0.15，value 1，entropy 0.0005，梯度范数上限 1，std 初值 0.05、下限 0.03。3000 轮含预热，每 250 轮及末轮保存 |

### 分阶段 Action Keep

步进前计算一次冻结参考均值。每次决策缓存 29 维均值、标量权重及类别。PPO 仍使用实际采样动作计算 log-prob。对整个 minibatch 计算 `mean(weight × mean_joint((μ_online − μ_ref)²))`，不按权重和再次归一化。只在线策略控制仿真。

| 决策类别 | 权重 |
|---|---:|
| 普通 LOCO、站立 | 0.25 |
| LOCO 高速或前进转向，沿用 vx ≥ 1.0 或 vx ≥ 0.4 且 abs(wz) ≥ 0.35 | 0.15 |
| APPROACH、恢复后的 FOLLOW | 0.25 |
| UP CORE、DOWN CORE，含首次触发及产生恢复的决策 | 0.50 |
| 实际 Push 后 25 个可感知决策 | 0 |

Push 在动作已采样、物理执行前施加，若当前决策为 k，免约束范围为 k+1 到 k+25。每环境首次 2–4 s，后续 5–8 s。Ground 的世界系水平速度增量各 ±0.20 m/s，Platform 各 ±0.10 m/s，要求距实际四边至少 0.40 m。Edge、UP、DOWN 和不满足净距的行跳过并重新排期，不开启屏蔽。局部 reset 清除对应窗口。

### 域随机化与消融

| 设置 | 默认与覆盖方式 |
|---|---|
| 课程 | 已完成 0/500/1000/1500 轮时 α 为 0.25/0.50/0.75/1.00，包含预热。固定强度可传 `env.sensors.curriculum_enabled=false env.sensors.fixed_alpha=1.0` |
| 深度增强 | 0.3–3.0 m。两路基础 σ 为 1 cm。在线远端 σ 为 1+2α cm。最终边缘缺失 30%、2×3 块缺失 0.5%、有效邻域高斯模糊 50%、异常帧 0.2%，四项概率乘 α。`env.depth_dr.enabled=false` 保留两路共用的 4A 基础噪声 |
| 本体 | 在线重力、角速度、关节角和关节速度均匀噪声半幅为 α 乘 0.05/0.20/0.01/1.5。只扰动入库的新样本。`env.sensors.proprio_enabled=false` |
| 外参 | 每环境启动时在 torso 坐标系平移各 ±2 mm，按相机安装坐标系的局部 ZYX 复合 yaw/pitch/roll，三轴 roll/pitch/yaw 半幅为 0.3°/0.5°/0.3°。写入实际相机局部位姿并读回。`env.sensors.extrinsics_enabled=false` |
| 动力学 | 机器人静/动摩擦 0.2–1.3/0.2–1.1，64 桶并限制动摩擦不超过静摩擦，恢复系数 0–0.5。沿用躯干 COM ±0.025/0.05/0.05 m 和躯干、踝、腕质量 0.8–1.2 倍。平台和地面保持原材质 |
| Push | `env.push.enabled=false`，计时、净距、增量及屏蔽时长位于 `env.push` |
| 动作保持 | `agent.algorithm.keep_enabled=false`。改为同一强噪声输入可传 `agent.algorithm.reference_obs_mode=same_as_actor`，默认 `stage4a`。分段权重为 `keep_loco`、`keep_fast_turn`、`keep_approach`、`keep_up_core`、`keep_down_core`、`keep_follow` |

上述覆盖项用于首训。续训恢复已保存的任务、课程和算法设置。Play 使用标称外参、无训练增强、无启动随机动力学、无 Push 和固定 20 ms 延迟。

## 3. 云端运行

在已激活的 Isaac Lab 环境中执行。首次运行先同步代码并设置公共变量。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
TASK=Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-v0
PLAY=Instinct-Composable-Stage5A-Depth-PPO-6612D-G1-Play-v0
INIT="$PWD/logs/instinct_rl/g1_composable_stage4a_depth_dagger_6612d/20261230_001403_Stage4A_6612D_d435i/model_7000.pt"
AMP_SOURCE="$PWD/logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt"
IK="$PWD/data/composable_parkour/v33b/climb58_up_ik.npz"
RUNS="$PWD/logs/instinct_rl/g1_composable_stage5a_depth_ppo_6612d"
test -f "$IK" || python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
```

### 8 轮短跑

```bash
bash train.sh --task "$TASK" --headless --num_envs 32 --max_iterations 8 \
  --logger tensorboard --run_name smoke \
  --init_checkpoint "$INIT" --amp_source_checkpoint "$AMP_SOURCE" \
  "env.v3.reference.ik_path=$IK" agent.algorithm.critic_warmup_iterations=2
```

- 前 2 轮 `Train/critic_warmup_active=1`、`Fusion/disc_updates=0`。第 3 轮观察 `Loss/surrogate_loss`、`Loss/keep` 和有效 AMP 窗口下的判别器更新。查看 `Critic/value_loss` 和 `Critic/explained_variance`。
- `Depth/alpha` 初始为 0.25，`Depth/timestamp_mismatches` 应持续为 0。比较 `Depth/actor_invalid_fraction` 与 `Depth/reference_invalid_fraction`。统计口径为每次新采集、交付前的像素，异常图像计为全部无效。
- 启动日志应出现相机外参差异及读回确认，首次自动 reset 后检查跨回合位姿不变。查看 `Stage5A/push/count`、`Stage5A/push/masked_fraction` 和 `Stage5A/keep/<类别>/{samples,mse,weighted_loss}`。短跑每环境仅 3.84 s，部分环境可能尚未发生 Push 或完成回合。
- 正式训练继续观察 `Transition/` 的成功、恢复、超时与跟踪分项、A.1 航向指标、`Fusion/valid_fraction`、`Perf/total_fps`、`Perf/gpu_allocated`。8 轮只用于验证链路。

### 正式训练

正式实验直接从 4A 和 C.2 初始化，保持默认 300 轮预热。

```bash
bash train.sh --task "$TASK" --headless --num_envs 128 --max_iterations 3000 \
  --logger wandb --log_project_name G1_Stage5A --run_name d435i_dr \
  --init_checkpoint "$INIT" --amp_source_checkpoint "$AMP_SOURCE" \
  "env.v3.reference.ik_path=$IK"
```

### 选取 5A 模型与追加 500 轮

```bash
ls -dt "$RUNS"/*/
read -r -p '输入 Stage 5A model_N.pt 的完整路径 > ' MODEL
```

仅在需要续训时执行下一条命令。Play 和导出直接使用所选的 `MODEL`。

```bash
bash train.sh --task "$TASK" --headless --num_envs 128 --max_iterations 500 \
  --logger wandb --log_project_name G1_Stage5A \
  --resume --load_run "$(dirname "$MODEL")" --checkpoint "$(basename "$MODEL")" \
  "env.v3.reference.ik_path=$IK"
```

### Play 与 ONNX

```bash
bash play.sh --task "$PLAY" --checkpoint "$MODEL" --num_envs 1 --play_group up --show_depth_camera
bash play.sh --task "$PLAY" --checkpoint "$MODEL" --exportonnx
```

图形回放可替换为 `--play_group loco`、`down` 或 `all`，综合回放建议 6 个环境。ONNX 导出在 AppLauncher 之前完成，输出模型同目录下的 `exported/model_N.onnx` 和 `exported/model_N.json`，输入 `obs[N,6612]`，输出 `actions[N,29]`。导出器会检查数值并打印最大动作绝对误差。

### Python MuJoCo Sim2Sim 交互回放

`scripts/sim2sim/play_stage5a.py` 只扫描 5A 的训练目录。省略 `--checkpoint` 时可在终端选择运行记录，每个记录取迭代数最大的 `model_N.pt`。也可以直接指定模型文件或运行目录。播放器使用在线 Actor、CNN 和 RMS，无需导出、教师、AMP 或 Isaac Sim。

```bash
python scripts/sim2sim/play_stage5a.py --spawn ground --speed 0.8 --show-depth-camera
python scripts/sim2sim/play_stage5a.py --checkpoint "$MODEL" --spawn platform --speed 0.8 --show-depth-camera
python scripts/sim2sim/play_stage5a.py --checkpoint "$MODEL" --spawn flat --headless --command 0.8 0 0 --seconds 10
```

沿用 4A 的 D435i 四帧预览和键盘控制。W/S 前后，A/D 侧移，Q/E 转向，可组合按键。空格停车，L 调限速，P 暂停，R 复位，Esc 退出。带箱体的场景可用 G/T 切换地面和台面起点。通过 `--platform-length`、`--platform-width`、`--platform-height` 调整箱体尺寸，单位为米。

### MuJoCo 配对筛查

```bash
python scripts/sim2sim/eval_stage4a.py --checkpoint "$INIT" --trials 20 --seed 42 --workers 8 \
  --output-dir logs/generalization_eval/stage5a/initial_4a
python scripts/sim2sim/eval_stage4a.py --checkpoint "$MODEL" --trials 20 --seed 42 --workers 8 \
  --output-dir logs/generalization_eval/stage5a/online_5a
```

分别检查两侧 `plan.json` 对应工况和 `summary.md`，按试次 ID 对齐平地、原箱、长平台、上下台和连续通过。默认是干净深度、标称安装、固定 20 ms，无训练增强或 Push。该结果仅用于判断能力保持。评价抗扰性还需要在两侧施加相同的噪声、安装偏差和外力并记录实际设置。原评测器的 `--teacher_checkpoint` 仅适用于 995D 教师。

## 4. 实现选择、检查与限制

- 相对任务书，使用 5A 专用初始化函数，避开旧的 995D 学生校验。冻结参考复用在线网络相同结构的独立 CNN、MLP 和 RMS，直接载入原始 4A 参数。两路本体历史交给 Isaac 的独立观测组，额外噪声由当前拍的 term 添加，以便避免重复读取时重新采样。
- 共享 PPO 只增加可选的存储类选择，避免先分配再替换整块视觉 rollout。Joint 的风格混合系数支持从 5A 合约读取，旧任务默认值不变。深度增强函数支持传入共用高斯样本及返回有效掩码。Play 直接复用 4A 环境类和独立的 5A 干净配置，Isaac 场景仍用原 Climb58 资产创建地形与事件。部署推理本身不需要参考动作、教师、判别器或 IK。
- 新增 17 项 CPU 测试通过。传感器 7 项、环境 4 项、PPO 4 项、配置与导出 2 项。另有 100 项相关回归测试通过，覆盖旧版 PPO、Joint、C.2、4A、D435i 和深度时序。测试使用原生视觉网络、合成权重、真实 Fusion 动作库和 Climb58 数据。手算 Keep 的三行样本得到 0.25，移除两份合成源权重后可从预热中途和正式 PPO 阶段恢复，AMP 池与冻结参考保持一致。
- 另以本地 Isaac Lab 的配置工具和模拟环境加载实际 5A Agent 配置，验证了 24 步、8 环境的 6612/639 维 CPU 采样、预热切换和存档配置恢复。独立导出测得 ONNX Runtime 对 PyTorch 最大绝对误差 `6.52e-8`，ONNX ReferenceEvaluator 对已更新的在线 Runner 最大绝对误差 `5.96e-8`。均为合成权重的接口验证。
- 实际云端权重、GPU 渲染、物理 Push、显存、吞吐量和真实运动表现待服务器验证。没有启动正式训练或 MuJoCo，没有改动 Unitree_deploy 或历史权重。

### 代码入口

| 目录 | 涉及文件 |
|---|---|
| `scripts/instinct_rl/` | `train.py`、`play.py` |
| `scripts/sim2sim/` | `play_stage5a.py`、`play_depth_6612.py`、`depth_robot.py` |
| `source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/` | `__init__.py`、`composable_depth_stage5a_cfg.py`、`stage5a_sensors.py`、`depth_distillation_utils.py`、`agents/instinct_rl_composable_depth_stage5a_cfg.py` |
| `source/instinct_rl/instinct_rl/composable_parkour/` | `depth_stage5a.py`、`stage5a_checkpoint.py` |
| `source/instinct_rl/instinct_rl/algorithms/` | `composable_depth_stage5a_ppo.py`、`__init__.py`、`ppo.py`、`action_keep_ppo.py`、`composable_joint_ppo.py` |
| `source/instinct_rl/instinct_rl/runners/` | `on_policy_runner.py` |
| `scripts/tests/` | `test_stage5a_env.py`、`test_stage5a_sensors.py`、`test_stage5a_ppo.py`、`test_stage5a_entry.py` |

在已安装 PyTorch、PyYAML、NumPy、ONNX 等依赖的环境中，可单独复现新增测试。

```bash
PYTHONPATH="$PWD/source/instinct_rl:$PWD:$PWD/scripts/tests" python -m unittest -v \
  scripts.tests.test_stage5a_sensors scripts.tests.test_stage5a_env \
  scripts.tests.test_stage5a_ppo scripts.tests.test_stage5a_entry
```
