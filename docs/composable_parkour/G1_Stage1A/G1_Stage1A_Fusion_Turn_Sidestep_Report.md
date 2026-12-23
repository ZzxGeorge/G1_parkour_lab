# Stage 1A Fusion 原地转向与侧移微调开发报告

2026-12-23 · 基线 `main@0219f80f3e19d92427f68717f628c8592dfca2a3` · [任务书](G1_Stage1A_Fusion_Turn_Sidestep_Codex.md)

## 结论与使用入口

- 在原 Fusion 训练任务上增加 `--fusion_step_tune`。默认关闭。使用当前基线时，27 个配置项扩展至 30 个，其中旧正向奖励仍为零，实际非零项从 26 个变为 29 个。
- 本机完成 CPU 数值、真实缓存、学习器、续训与评测检查。没有启动正式训练。**尚无证据证明策略减少了擦转或侧移拖脚**，需用同一个原始模型先复测，再追加 500 轮进行配对比较。
- 服务器先运行 `bash scripts/tools/smoke_fusion_steps.sh`。第 6 节给出正式实验、复测和回放命令。所有输出使用新目录。未执行 Git 提交、推送，未更改两份用户任务书、原模型、数据和已有日志。

## 1. 变更范围

| 文件 | 变更 |
|---|---|
| `scripts/instinct_rl/train.py` | 增加 Fusion 训练专用开关，在 Hydra 完成覆盖、选定断点后且在 `gym.make` 前应用。续训日志后缀允许来源目录没有下划线，标准时间戳后缀不变 |
| `source/instinctlab/instinctlab/tasks/locomotion/config/g1/fusion_step_tune.py` | 新增实例配置工厂、原奖励表对照与旧版本兼容 |
| `source/instinctlab/instinctlab/tasks/locomotion/mdp/fusion_rewards.py` | 提取原足底测点运动学，新增三个向量化奖励与当步诊断 |
| `source/instinct_rl/instinct_rl/amp_fusion/metrics.py` | 从奖励计算时刻采集转向、侧移分组统计 |
| `source/instinct_rl/instinct_rl/algorithms/omni_loco_amp_fusion.py` | 仅在精简日志保留 `StepTune/` 前缀，学习与加载逻辑不变 |
| `scripts/instinct_rl/eval_amp_fusion.py` | 增加可选足部探针、trace 和筛查配置，Play 奖励总和不变 |
| `scripts/instinct_rl/amp_fusion_eval.py` | 新增分窗口足部指标，复用原有效掩码、接触去抖和足滑统计 |
| `scripts/instinct_rl/compare_fusion_steps.py` | 新增两份 Fusion Play JSON 的同协议对比 |
| `scripts/tests/test_fusion_step_rewards.py`、`scripts/tests/test_fusion_step_tune.py` | 新增奖励、配置、日志、CLI 与真实学习器续训测试 |
| `scripts/tests/test_amp_fusion_foot_metrics.py`、`scripts/tests/test_compare_fusion_steps.py` | 新增事件、指标、导出、旧报告兼容与对照测试 |
| `scripts/tools/smoke_fusion_steps.sh` | 新增服务器 32 环境短训、续训、模型与同协议评测验证 |
| `docs/composable_parkour/G1_Stage1A/G1_Stage1A_Fusion_Turn_Sidestep_Report.md` | 本报告与使用说明 |

## 2. 训练信号与量纲

### 当步指令与足底几何

`base_velocity` 提供平移指令 $(v_x,v_y)$，单位 m/s，偏航指令 $w$，单位 rad/s。门控与奖励一起在自动重置和下一次指令刷新前计算。以下用 $[P]$ 表示指示函数，$C(x)$ 表示截断到 $[0,1]$。

- 转向 $T=[\sqrt{v_x^2+v_y^2}\le0.08 \land |w|\ge0.35]$。
- 侧移 $S=[|v_x|\le0.08 \land |v_y|\ge0.15 \land |w|\le0.20]$。
- 激活 $A=T\lor S$。零指令、纯前进、纯后退及超出阈值的混合运动不产生新增奖惩。

机器人与接触传感器分别创建 `_feet` 选择器，均按左、右 `ankle_roll_link` 有序解析，各项独立持有配置。$F_i$ 取当前 `net_forces_w` 的世界 Z 分量，单位 N。$a_i,c_i$ 为传感器当前离地、接触时间，单位 s，随物理步 0.005 s 更新。$\omega_i$ 是 `body_link_vel_w[...,5]` 的有符号世界 Z 角速度。旋拧是代理量，无法直接反映接触面的摩擦力矩。

对每脚令 $r_i=R_i(0.04,0,-0.035)^T$ m。沿用原方法计算足底点 $p_i=p_{link,i}+r_i$、$u_i=v_{link,i}+\boldsymbol\omega_{link,i}\times r_i$，高度 $z_i$ 扣除环境原点 Z。链接原点速度已经过质心修正。偏移张量按设备、数据类型和偏移量缓存。两脚高度相减可消去共同地面偏置。

### 三项新增奖励

**承重旋拧 `loaded_foot_spin`**，权重 −0.12。每脚 10 N 以下不罚，10 至 70 N 线性增加，允许 0.15 rad/s 的轻微转动。

$$
U=\sum_i C((F_i-10)/60)\max(|\omega_i|-0.15,0),\qquad
r_{\rm spin}=A\min(U,1.6).
$$

记录 $U$ 的均值和最大值以检查短促大扭转。评测另用无死区、无负载加权和无截断的 $|\omega_i|$。这项在足底点速度为零时仍能检测旋拧，离地转脚无承重惩罚。

**移动摆脚 `moving_swing_clearance`**，权重 +0.20。$j$ 为对侧脚。定义

$$
V_i=[F_i<5 \land c_i=0 \land a_i\ge0.04 \land F_j>30 \land c_j\ge0.04],
$$
$$
L_i=C((z_i-z_j-0.01)/0.035),\qquad
M_i=\tanh\!\left(\frac{\sqrt{\|u_{i,xy}\|^2+(0.08\,\omega_i)^2}}{0.25}\right),\qquad
W_i=C((0.45-a_i)/0.15).
$$

转向时 $(d,b)=(w,\omega_{root,z}^{world})$。侧移时 $d=v_y$，$b=\cos(\psi)v^{world}_{root,y}-\sin(\psi)v^{world}_{root,x}$，只消去根部 yaw。按实际沿令进展门控

$$
P=C\!\left(\frac{\mathrm{sign}(d)b}{\max(0.5|d|,0.05)}\right),\qquad
r_{\rm swing}=A\,P\sum_i V_iL_iM_iW_i.
$$

离地相对高度从 1 cm 开始计分，4.5 cm 饱和。0.08 m 等效半径使摆脚转向也能得分。离地 0.30 s 后线性衰减，0.45 s 起为零。双支撑、双脚腾空、反向或无进展、悬空静止均没有该正奖励。不指定相位、步频、步长或先迈哪只脚。

**转向双脚腾空 `turn_flight`**，权重 −1.00。

$$
r_{\rm flight}=T[a_L>0.06 \land a_R>0.06].
$$

严格超过 0.06 s 才计分。侧移仍由原 `flight_low_speed` 保护。该项要求平移模长在 [0.10, 0.75] m/s 且 $|w|<0.35$ rad/s，与转向门控互斥。

### 每步实际增量

三个函数只返回未加权 `[N]`。Isaac Lab RewardManager 乘权重和控制步长 0.02 s，Fusion 将任务分量乘 0.70。原四帧 AMP 的有效风格项仍为 $0.30\times0.02\times4.0\times\max(0,1-(D-1)^2/4)$，无效窗口风格为零。默认微调的每步混合奖励增量为

$$
\Delta r=0.014(-0.12r_{\rm spin}+0.20r_{\rm swing}-r_{\rm flight}).
$$

| 例子 | 函数输出 | 乘权重 | 乘 dt 后的任务增量 | 进入混合奖励的增量 |
|---|---:|---:|---:|---:|
| 单脚充分承重、1 rad/s | 0.85 | −0.102 | −0.00204 | −0.001428 |
| 双脚充分承重、各 1 rad/s | 1.60 | −0.192 | −0.00384 | −0.002688 |
| 有效进展、高度饱和、等效速度 0.25 m/s、时间窗为 1 | 0.761594 | +0.152319 | +0.003046 | +0.002132 |
| 纯转向双脚超时腾空 | 1 | −1 | −0.020 | −0.014 |

**参考数据复核**　只读 `data/amp_fusion/v1/poses.npz` 与清单。当前数据为 17 段 WR 和 151 段 MD，指纹 `64e82a7f989bb051f5a75ddfedf40f28bafff98b3d8675aef6887152661cbb98`。使用仓库 Rev10 URDF 正运动学、原 MD episode 标签及同一测点。每段取两脚高度差绝对值的时间 P95，再取组内中位数。`vy_only` 保留 48 段，结果 5.2076 cm，`wz_only` 保留 31 段，结果 4.8641 cm。未做力筛选，这两组数据只为饱和区间提供参考。

## 3. 完整奖励表与兼容性

以下是当前 `0219f80` 默认值与带开关的对照。权重均未乘 dt 和任务混合系数。破折号表示未注册。

| 训练项 | 原 Fusion | 开启微调 | 条件或主要参数 |
|---|---:|---:|---|
| `track_lin_vel_xy_exp` | 1.5 | 1.5 | yaw 系线速度，0.35 和 0.50 双尺度各半 |
| `track_ang_vel_z_exp` | 1 | 1 | 世界 Z，std 0.5 |
| `lin_vel_z_l2` | −1 | −1 | 根部垂直速度平方 |
| `ang_vel_xy_l2` | −0.05 | −0.05 | 根部水平角速度平方和 |
| `energy` | −0.001 | −0.001 | 各关节功率向量 L2 范数 |
| `dof_acc_l2` | −2.5e−7 | −2.5e−7 | 关节加速度平方和 |
| `action_rate_l2` | −0.01 | −0.01 | 连续动作差，重置首步屏蔽 |
| `undesired_contacts` | −1 | −1 | 膝、肩 roll、肘、骨盆、躯干、腕，阈值 1 N |
| `body_orientation_l2` | −2 | −2 | 躯干倾斜 |
| `flat_orientation_l2` | −1 | −1 | 骨盆倾斜 |
| `termination_penalty` | −200 | −200 | 排除超时 |
| `feet_slide` | −0.30 | −0.30 | 近三帧力模长最大值大于 1 N 的踝部质心水平速度之和 |
| `feet_force` | −0.003 | −0.003 | 双脚 Fz 向量范数超过 500 N，超额封顶 400 N |
| `feet_too_near` | −2 | −2 | 双踝距离小于 0.16 m |
| `feet_stumble` | −2 | −2 | 任一脚水平力模长超过垂向力绝对值的 5 倍 |
| `dof_pos_limits` | −2 | −2 | 关节位置超限 |
| `joint_deviation_hip` | −0.15 | −0.15 | 静止髋 yaw/roll 与腰，比例 1 |
| `joint_deviation_arms` | −0.10 | −0.10 | 静止上肢，比例 1 |
| `joint_deviation_legs` | −0.05 | −0.05 | 静止髋 pitch、膝、踝，比例 0.42 |
| `ankle_torque` | −0.0001 | −0.0001 | 踝 pitch/roll 力矩平方和 |
| `ankle_action` | −0.001 | −0.001 | 踝 pitch/roll 动作 L1 |
| `hip_roll_action` | −0.30 | −0.30 | 髋 roll 动作 L1 |
| `hip_yaw_action` | −0.20 | −0.20 | 髋 yaw 动作 L1 |
| `feet_y_distance` | −2 | −2 | 侧向、偏航绝对值低于 0.1、0.35 时，足距带 0.15 至 0.25 m |
| `foot_clearance_reward` | 0 | 0 | 保留关闭，旧参数 0.08、0.05、2.0 |
| `foot_clearance` | −1 | −1 | 平移模长加偏航绝对值大于 0.10，测点离 0.10 m 的绝对误差乘水平速率 |
| `flight_low_speed` | −1 | −1 | 低速平移且小偏航，双脚离地均超过 0.06 s |
| `loaded_foot_spin` | — | −0.12 | 转向或侧移，按负载加权 |
| `moving_swing_clearance` | — | +0.20 | 转向或侧移，单支撑、移动与进展 |
| `turn_flight` | — | −1 | 只补纯转向持续腾空 |

### 配置与断点处理

- 不增加 Gym ID、全局类字段或默认占位项。实例深拷贝后追加三个 RewardTermCfg，供当前 Isaac Lab 的 `RewardManager` 与 `class_to_dict` 读取。开关用于非 Fusion 训练任务、Play 或其他路线均报错。当前管理器使用 `deepcopy`。以后若在安装奖励后单独调用 `cfg.rewards.copy()`，底层 `dataclasses.replace` 会丢失这三个实例字段，需保持当前调用顺序。
- 保留 368/99/29 维接口、scale 1.0、Rev10 BeyondMimic PD、50 Hz、前向扫描、双库、四帧判别器、指令采样和课程、RSI、归一化、网络、噪声与 PPO 参数。旧五阶段、PPO、原 AMP、Fusion 默认训练与 Play 继续使用原配置。未改 `play.py`、原注册或既有测试断言。
- 开启开关续训会先在 CPU 上读取 `fusion_contract.rewards`，打印原配置与来源模型的基础项差异。按断点恢复可匹配的权重和普通参数，保留 Hydra 显式覆盖，不从模型导入函数或场景选择器。历史 `cd4158f` 的表只有 26 项，`feet_slide=-0.25`，且没有 `foot_clearance`。从该版本起步会保留这两点，得到 29 项，以免同时引入后来两处奖励变化。当前版仍严格按上表。若来源缺少可核对的奖励表、本地没有相应函数，或试图同时启用旧全局正奖励，会明确报错。
- 沿用原 `--resume`。原验证仍严格检查非奖励契约，恢复模型、PPO 与判别器优化器、判别器统计、策略和价值归一化、学习率与指令时钟。新仿真场景、历史窗口与 replay 按原规则重新开始。`params/fusion.yaml` 记录 `resume_reward_changes`，新模型保存实际奖励表。再续训要重复 `--fusion_step_tune`，否则回到当前代码默认奖励。做 −0.08 试验时也需重复传权重选项。

## 4. 训练日志与同协议评测

**训练日志**　只在三项启用后记录 `StepTune/turn/` 与 `StepTune/side/`，TensorBoard 标签前有 `Train/`。分母是本次 rollout 中该门控命中的环境控制步数 `steps`。计数为零时，日志的占位零没有统计意义。统计使用奖励计算时保存的门控，避免将切换和重置后的指令归给前一步。

- 三项各有 `_mean` 和 `_fraction`，分别是未加权原始值的条件均值与大于零的比例。惩罚项的原始值也是正数。另记录 `spin_unclipped_mean/max` 对应的均值与最大值。
- `valid_swing_fraction` 只要求真实支撑与离地。`moving_swing_clearance_fraction` 还要求正高度、移动、未超时和沿令进展。两者差距大时先检查这些门控。
- `left_swing_s`、`right_swing_s` 汇总各脚有效摆动秒数，`left_landings`、`right_landings` 按接触时钟首次触地计数，排除重置首步。这些是所有环境的合计。训练接触计数和评测的完整有效换脚事件口径不同。

**评测入口**　`--foot-diagnostics` 只用于打分的 Fusion Play。在速度奖励探针内旁路重算同一组未加权信号，实际 Play 任务奖励不变。新增 `foot_omega_z`、`site_z`、`valid_swing` 为 `[T,N,2]`，按左、右排列。三项奖励与 `spin_unclipped` 为 `[T,N]`。失效、超时、终止当步、之后的新回合与补齐步不进入统计。NPZ 占位零必须结合 `valid` 解读。旧记录缺少新字段时，报告标作 `null` 或 `N/A`。

**同协议比较**　28 个场景，每场景 32 个并行副本，先站 2 s。重点看 `turn_left/right` 的 ±1 rad/s 转向 6 s、左右 0.3/0.5 及 0.25/0.45 m/s。前进 0.5/1.0、后退 0.3/0.5、站立、连续切换以及其余场景都保留。原 `weak_direction_screen_pass` 不含纯转向。原 `--baseline-report` 仍只用于旧 AMP 对 Fusion。

- 每份 JSON 从 `cases.turn_left.segments[1].foot_diagnostics` 等位置读取 `all`、`first_second`、`steady`。首秒和剔除首秒后的稳态分开。`reward_signals` 包含激活率、原始均值、最大值及有效摆动时间。新旧比较使用 `cases.<场景>.segments[i].<窗口>.<指标>.before/after/delta`，差值为后减前。比较脚本核对任务、协议、种子、副本数、时间、指令与初态哈希、实际动力学哈希、接触与筛查设置。
- 接触按 $F_z>10$ N、连续两帧确认切换。承重旋拧为接触脚样本的原始 $|\omega_z|$ 均值、P90，另分左右脚。`slip_mps` 沿用原水平速度统计。报告还给出单支撑、双支撑、腾空、同步落地、跌倒和无效比例。
- `spin_per_rad` 先用窗口开始前的根朝向和窗口内每帧朝向做 unwrap，再计算每副本 $\sum_t\sum_i contact_{ti}|\omega_{ti}|\Delta t/|\Delta yaw|$，最后取均值。只接受整回合完成且该窗口沿令净转角至少达到目标 70% 的副本。停转、反向、转角不足和未完成计入 `turn_failures`，未完成另列 `turn_incomplete`。没有合格副本时比值为空。跟踪同时看原始有符号速度、沿令速度、wz RMSE、实际转角和漂移。
- 有效落地要求同一指令内完整离地后再次接触，离地至少 0.06 s，对侧全段支撑，足底相对高度峰值至少 0.02 m。跨首秒的事件归落地窗口，不跨指令借步。左右次数分别记录，另报同副本双脚均有有效落地的副本数、交替率与峰值中位数。同步落地单列并中断配对。无事件时计数为零，峰值和无可用相邻对的交替率为空。

## 5. 测试记录与服务器验证

本机为 Windows，Python 3.10.11、PyTorch 2.12.0 CPU。使用仓库实际 Fusion v1 数据。未安装可启动的 Isaac Lab / Isaac Sim，PyTorch 无 CUDA。本机两个 `logs/instinct_rl/model_*.pt` 都不带 Fusion 标记，未将其用作 Fusion 断点。

| 检查 | 实际结果 |
|---|---|
| `python scripts/check_repo.py` | 通过。解析 324 个 Python 文件，36 个 Gym 注册含 12 个 Baseline、2 个 AMP、2 个 Fusion，2 个 Rev10 URDF 各 35 个网格，5 个选段及 11 个 NPZ 校验通过 |
| `python -B -m unittest discover -s scripts/tests` | 共 244 项，236 通过，8 项依赖可选 MuJoCo 的测试跳过 |
| 额外使用本机已有 `tmp/mj_local` 依赖复跑 | 244/244 通过。再设 `FUSION_CPU_FULL=1 FUSION_CPU_SMOKE_ITERS=20`，244/244 通过，80.200 s |
| 本次新增的 26 项 | 奖励数值 8、配置/续训/探针 5、足部指标 8、同协议比较 5，均通过 |
| 16,384 组随机输入交叉检查 | 与 HEAD 的跟踪、低速腾空、净空三项逐位相同。对独立 NumPy 实现，新项最大绝对误差分别为 0、$2.85\times10^{-6}$ 以内、0 |
| 本地 Isaac Lab 源码 CPU 复核 | 使用实际 configclass、RewardTermCfg、SceneEntityCfg、RewardManager 与模拟场景、传感器。验证机器人 [19,20] 与传感器 [11,10] 独立解析。六组混合输入的旧 27 列逐位一致，新增项任务增量最大绝对误差小于 $2\times10^{-9}$。验证序列化，以及当前 27→30、历史 26→29、再次 30→30 |
| CPU 学习器与续训 | 32 个合成环境、24 步/轮，完整判别器与真实运动库。原配置 20 轮，恢复后开关续 2 轮，时钟 480→528。检查权重、两个优化器、判别器、归一化及学习率，新增恰好三项，保存再载无额外差异，省略开关回到默认 |
| JSON/NPZ 与筛查 | 28 场景 × 32 副本合成轨迹，形状 [650,896,2]，390,400 个非填充控制步。完成写入、自比较、旧字段兼容、失效边界与不同协议拒绝。另验证 2 副本独立命令行对比 |
| 冒烟脚本 | 已通过 `bash -n`，两段内嵌校验均在 CPU 生成的断点、YAML、日志和合成轨迹上通过 |
| `python scripts/instinct_rl/check_amp_fusion_configs.py --headless` | 本机启动时缺 `isaaclab.app`，报 `ModuleNotFoundError: No module named 'isaaclab'`。未执行真实 Kit 注册检查、GPU 物理仿真、用户模型训练与回放 |

以上 CPU 检查只验证代码、数值与数据流，不判断策略优劣。训练服务器在含此次改动的仓库根目录、原 Isaac Lab 环境中执行下列命令即可做真实短验证。

```bash
bash scripts/tools/smoke_fusion_steps.sh
```

脚本在 `logs/fusion_steps_smoke.XXXXXXXX` 下运行仓库与原配置检查，单 GPU 32 环境原配置 20 轮，带开关续 2 轮，验证 `model_20.pt`、`model_22.pt`、奖励差异、指令时钟、日志和非奖励契约。随后移除对训练清单的环境变量依赖，用 Play 各评 28 场景 × 2 副本并比较。短训即便大量跌倒也只用于检查链路。此命令不加载生产模型。

## 6. 正式实验命令

以下各段在同一个 Bash 会话执行。仓库需含本次未提交的修改，原训练环境已经激活。将 `CKPT` 指向最自然的原始 Fusion 模型，并保留该运行目录中的 `params/agent.yaml`。下面的 4096 和 42 是示例，按来源记录设置训练并行量和 seed。评测两次固定使用相同 seed、32 副本。如果原训练改过非默认参数，在 `EXTRA` 数组中保留相同覆盖。程序不会自动启动这些命令。

### 6.1 确认来源并评测原模型

```bash
set -euo pipefail
export PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
TRAIN=Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0
N=4096
SEED=42
EXTRA=()
# 先在当前 shell 设置 CKPT，例如 export CKPT=/path/to/run/model_20500.pt
: "${CKPT:?请先设置原始 Fusion 模型的 CKPT 路径}"
CKPT="$(realpath -e -- "$CKPT")"
RUN="$(dirname "$CKPT")"
test -s "$RUN/params/agent.yaml"
test -s "$G1_FUSION_MANIFEST"
RUN_PATTERN="$(python -c 'import pathlib,re,sys; p=pathlib.Path(sys.argv[1]); print(p.parent/(re.escape(p.name)+"$"))' "$RUN")"
MODEL_PATTERN="$(python -c 'import pathlib,re,sys; print(re.escape(pathlib.Path(sys.argv[1]).name)+"$")' "$CKPT")"
mkdir -p logs
OUT="$(mktemp -d "$PWD/logs/fusion_steps.XXXXXXXX")"
printf 'OUT=%s\n' "$OUT"
python - "$CKPT" <<'PY'
import sys, torch
s = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
assert s["fusion_method"] == "g1_amp_fusion_v1"
r = s["fusion_contract"]["rewards"]
print("Iteration", s["iter"], "fingerprint", s["fusion_contract"]["fingerprint"])
print("Reward weights", {k: v["weight"] for k, v in r.items()})
print("Baseline clearance", r.get("foot_clearance"))
PY
python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$PLAY" \
  --checkpoint "$CKPT" --replicas 32 --seed "$SEED" --foot-diagnostics \
  --output "$OUT/before.json" --trace "$OUT/before.npz"
```

### 6.2 追加 500 轮

`--max_iterations 500` 在本仓库表示从 `current_learning_iteration` 继续 500 轮。下方按旧断点的实际 `iter + 500` 精确选取新文件，若候选数量不为 1 则停止。

```bash
bash train.sh --task "$TRAIN" --headless --num_envs "$N" --seed "$SEED" \
  --resume --load_run "$RUN_PATTERN" --checkpoint "$MODEL_PATTERN" \
  --max_iterations 500 --run_name fusion_step_tune --logroot "$OUT/train" \
  --fusion_step_tune "${EXTRA[@]}" 2>&1 | tee "$OUT/train.log"

NEW_CKPT="$(python - "$CKPT" "$OUT/train" <<'PY'
from pathlib import Path
import sys, torch, yaml
def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)
old = read(sys.argv[1])
n = old["iter"] + 500
path, = Path(sys.argv[2]).glob(f"*/model_{n}.pt")
new = read(path)
assert new["iter"] == n
assert new["command_curriculum"]["steps"] == old["command_curriculum"]["steps"] + 500 * 24
a, b = old["fusion_contract"], new["fusion_contract"]
base, tuned = a.pop("rewards"), b.pop("rewards")
assert a == b
changes = yaml.full_load((path.parent / "params/fusion.yaml").read_text())["resume_reward_changes"]
added = {"loaded_foot_spin", "moving_swing_clearance", "turn_flight"}
assert set(changes) == added and tuned.keys() - base.keys() == added
assert all(tuned[k] == v for k, v in base.items())
assert all(changes[k] == {"before": None, "after": tuned[k]} for k in added)
print(path.resolve())
PY
)"
printf 'NEW_CKPT=%s\n' "$NEW_CKPT"
```

上述断言用于首次从未带微调项的原始断点做三项增量对照。若明确追加了其他覆盖或从带开关的模型继续训练，按实际实验检查 `params/fusion.yaml`，不要把其他变化算作三项增量。

### 6.3 复测与对比

```bash
python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$PLAY" \
  --checkpoint "$NEW_CKPT" --replicas 32 --seed "$SEED" --foot-diagnostics \
  --output "$OUT/after.json" --trace "$OUT/after.npz"
python scripts/instinct_rl/compare_fusion_steps.py \
  "$OUT/before.json" "$OUT/after.json" --output "$OUT/comparison.json"
```

### 6.4 同视角回放

在有图形显示的机器上运行，不加 `--headless`。下面依次播放原模型和新模型。修改 `CASE` 可看 `turn_right`、`left_0.3`、`right_0.5`、`stand`、`left_to_right` 等，`--view front` 可看正面。

```bash
CASE=turn_left
for MODEL in "$CKPT" "$NEW_CKPT"; do
  python scripts/instinct_rl/eval_amp_fusion.py --task "$PLAY" --checkpoint "$MODEL" \
    --seed "$SEED" --view side --view-case "$CASE"
done
```

## 7. 首轮选择与后续调整

1. 先看 `turn_failures`、`turn_incomplete`、沿令速度、wz RMSE、转角和漂移，再看双脚腾空、同步落地、跌倒和无效比例。查看原始数据，排除停转、降速或跳步使得擦转看似变小。
2. 左右转向分别检查。基线本身跟踪正常时，建议微调后稳态沿令角速度达到目标 80%，且保留基线的 90%。`turn_screen` 在速度条件满足且两边模型各有完成足够转角的副本时才给出旋拧下降判断。初筛目标为两侧稳态接触旋拧均下降约 20% 或更多。若基线跟踪已不足，先分析跟踪，不能只看这个筛查结果。
3. 确认有效落地来自同一副本的双脚，检查左右事件数、交替比例、峰值和 `spin_per_rad`，避免单脚反复蹭动或短促猛扭。侧移同时看 `slip_mps`、沿令速度、原成功率及抬脚。前进、后退、站立和连续换令均不应有明显回退。满足这些条件再考虑从新模型续 500 轮，仍带开关，另开目录。
4. 若转速下降，回到**同一个原始模型**，用新 `OUT` 重跑首轮，训练命令仅增加 `--fusion_spin_weight -0.08`。若接触旋拧仍大而跟踪正常，先看未截断峰值和受力，再单独试死区或权重。若 `valid_swing_fraction` 接近零，先查左右脚解析、接触时钟、Fz 及指令门控。若有效离地不少但得分少，再查高度、速度和进展，必要时单独试 `lift_range` 或 `motion_scale`。若双脚腾空增加，优先核对实际离地时长与 `turn_flight` 的触发比例。暂不同时修改多个参数或加入步态相位。
