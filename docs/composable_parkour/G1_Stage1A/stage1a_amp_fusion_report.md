# G1 Stage 1A Fusion 方案 B 开发报告

2026-12-22 · 工程起点 [main / 9994545](https://github.com/ZzxGeorge/G1_parkour_lab/tree/999454500f19375a70ad05b3fd105d44a38a15a6) · [执行手册](stage1a_amp_fusion.md)

**结论**　已实现独立的四帧 AMP 平地行走教师、真实双库制备、定向复位、连续换令与配对评测。CPU 上的数据审计、195 项测试、完整尺寸判别器更新与短续训均通过。当前机器没有可运行的 Isaac Sim、Isaac Lab 或 CUDA，物理冒烟和新旧模型实测仍待云端执行。未启动正式训练。没有证据据此断言后退、侧移或自然性已经改善。

## 1. 代码边界与交付清单

| 路线 | 环境和模型入口 | 数据和观测 |
|---|---|---|
| 原五阶段 | 沿用全部原 ID、路径和默认寻址 | 原 OmniLoco 教师 623 维，Stage 2 仍要求 623 维 |
| 既有 AMP | `Instinct-Unified-OmniLoco-AMP-G1-v0` 及对应 Play | PHP + WR 或仅 WR，Actor 368 维 |
| Fusion Train | `Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0` | WR + MD，Actor 368 维，`OmniLocoAmpFusionPPO` |
| Fusion Play | `Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0` | 普通 PPO 推理，无示范、RSI、自动序列或 D |

Fusion 实验名为 `g1_unified_omni_loco_amp_fusion`，日志与导出在独立实验目录内。方法标识 `g1_amp_fusion_v1`。本次按用户最后的明确要求将实现和数据提交至 GitHub，这覆盖任务书中“原始数据与转换缓存留在本地”和“不提交推送”的约束。起始工作区仅有用户的 Fusion 任务书未跟踪，按交接约定保留在本地。未变更分支、已有模型、旧数据和训练输出。

### 新增文件

| 位置 | 文件和职责 |
|---|---|
| `source/instinctlab/instinctlab/tasks/locomotion/config/g1/` | `omni_loco_amp_fusion_env_cfg.py` 定义独立运行环境、Train/Play 配置、动作与扫描检查。`agents/omni_loco_amp_fusion_cfg.py` 定义 Hydra 可配置的训练与回放参数 |
| 同一任务包 `mdp/` | `fusion_commands.py` 管理普通指令和序列。`fusion_rewards.py` 实现双尺度跟踪、足底离地高度惩罚和双脚腾空约束。`fusion_rsi.py` 匹配并写入完整参考状态 |
| `source/instinct_rl/instinct_rl/amp_fusion/` | `__init__.py`、`prepare.py`、`data.py`、`sampling.py`、`features.py`、`learner.py`、`metrics.py` 分别负责包入口、转换、读取、抽样、统一特征、判别器与回放、日志 |
| 同一算法包 `algorithms/` | `omni_loco_amp_fusion.py` 继承通用 PPO，管理交互、优化和续训兼容性检查 |
| `scripts/tools/` | `prepare_amp_fusion.py`、`smoke_amp_fusion.sh` |
| `scripts/instinct_rl/` | `check_amp_fusion_configs.py` 检查三套配置的隔离性。`eval_amp_fusion.py` 运行仿真。`amp_fusion_eval.py` 生成场景并独立计算指标 |
| `scripts/tests/` | `test_amp_fusion_data.py`、`test_amp_fusion_env.py`、`test_amp_fusion_learner.py`、`test_amp_fusion_eval.py` |
| `data/amp_fusion/` | `README.md`、`motiondecode/README.md`、`motiondecode/meta/info.json`、`motiondecode/data/chunk-000/file-000.parquet`、`v1/manifest.json`、`v1/poses.npz`、`v1/audit.json` |
| 本报告目录 | `stage1a_amp_fusion.md`、`fusion_reward_table.json`、`stage1a_amp_fusion_report.md` |

### 修改的既有文件

- `.gitattributes` 保持上游原始字节及缓存格式。`.gitignore` 仅追加 Fusion 的离线缓存和隔离依赖目录。
- `locomotion/config/g1/__init__.py` 追加两个字符串注册。`instinct_rl/algorithms/__init__.py` 增加算法短名。注册不读数据、不导入 PyArrow。
- `scripts/check_repo.py` 增加新 ID 的必检项。`scripts/instinct_rl/check_amp_configs.py` 在原 PPO 断言不变的前提下将旧 AMP 的三条范围断言更新到起始提交已有的 CmdV4。原断言落后由源码对照确认，本机在 AppLauncher 导入处已中断，未实际运行到该断言。
- `scripts/instinct_rl/train.py` 仅当算法提供 `fusion_summary` 时额外保存 `params/fusion.yaml`。原 `agent.yaml`、`env.yaml` 照常写入。
- `instinct_rl/runners/on_policy_runner.py` 增加两个由新算法启用的选项。Fusion 周期存档按已完成轮数编号，避免先保存再加一造成的控制步偏差。单奖励统计在设备上缓存，每轮集中传回 CPU。旧算法维持原先计数和日志行为。

原 flat、OmniLoco、旧 AMP 环境、PPO 算法、旧判别器、旧动作加载器、CLI 解析、Play 和旧评测脚本均未改动。Fusion 复用旧 AMP 独立配置中的 Rev10 场景、策略观测、执行器、随机化及奖励定义，通过新的配置实例覆盖差异。运行时直接使用独立的 `InstinctRlEnv` 子类，绕开双帧专用假设。没有为 Stage 2 补零、重训或移植教师。

## 2. 数据制备与实测覆盖

来源见[数据包说明及版本](../../../data/amp_fusion/README.md)。WR 为 [AMP_mjlab 6c7a294](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/assets/motions/g1/amp/WalkandRun)，MD 为 [Legged Lab 4a51f6b 选段](https://github.com/zitongbai/legged_lab/tree/4a51f6b37547e84de53f6a430c76b940c09fb01c/datasets/lerobotv3_data/g1_amp_motiondecode_50hz)，原始数据来自 [Chingmu / CMRobot MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode)。保留来源、片段 ID、引用与校验和。代码许可与数据授权分别记录，尚未核实适用于两库的独立再分发条款。

| 来源 | 原始条数 | 原始帧 | 入库条数 | 入库帧 | 四帧窗 |
|---|---:|---:|---:|---:|---:|
| WR | 17 | 7,417 | 17 | 7,417 | 7,366 |
| MD | 160 | 24,160 | 151 | 22,801 | 22,348 |
| 总计 | 177 | 31,577 | 168 | 30,218 | 29,714 |

WR 使用已有 Rev10 骨架与重采样校验。MD 按 episode、frame 核对帧序、时间戳、关节名和数值，按名称排列为 `G1_JOINT_ORDER`，根姿态从 XYZW 转 WXYZ，归一并连续化片内符号。物理量统一为米、弧度、50 Hz。仅允许两库真实片内窗口。结构错误直接中止，单片异常在[拒绝清单](../../../data/amp_fusion/v1/manifest.json)留痕。

- MD 137 的左腕 yaw 在 55→56 帧从 −0.0612 跳到 −1.6275 rad，约 78.313 rad/s。该片共 13 帧左腕 yaw 硬限越界，另有 4 处关节速度差分超过 40 rad/s，整条隔离。
- MD 152–159 由同一姿态生成，按合成标记与恒定姿态识别，全部排除。保留真实运动中的站立与刹停。未按编号写死规则。
- 各片分别计算关节和骨盆速度，中央差分与端点单边差分不跨片。RSI 在 FK 后按每脚四个碰撞球将最低点至少抬到 2 mm，校正仅用于复位。每片末帧仍用于 D，排除末帧后的 RSI 候选共 30,050 个。

### 专家采样

按 yaw 系平滑速度标记三个相邻区间，中心需持续同类且三者相同，否则为 `other`。低速后退、左移、右移以对应主轴绝对速度 0.15–0.50 m/s 划分。`run` 是速度标签，`other` 也包含短动作。表中统计为重叠窗口数，真实抽样由训练采样器在 CPU 用 seed 42 进行 200,000 次。

| 桶 | WR | MD | 目标 | 命中数 | 实测 |
|---|---:|---:|---:|---:|---:|
| forward | 1099 | 5718 | 23% | 46114 | 23.0570% |
| run | 1055 | 704 | 5% | 10013 | 5.0065% |
| back_low | 199 | 643 | 12% | 23982 | 11.9910% |
| back_other | 1029 | 2427 | 5% | 9902 | 4.9510% |
| left_low | 34 | 2237 | 8% | 16143 | 8.0715% |
| left_other | 446 | 1165 | 4% | 8001 | 4.0005% |
| right_low | 130 | 2211 | 8% | 15762 | 7.8810% |
| right_other | 344 | 1212 | 4% | 7979 | 3.9895% |
| pivot | 212 | 3066 | 8% | 16202 | 8.1010% |
| turn | 831 | 158 | 8% | 16227 | 8.1135% |
| stand | 1559 | 1728 | 7% | 13809 | 6.9045% |
| other | 428 | 1079 | 8% | 15866 | 7.9330% |

每桶内源质量为 `N[源,桶] / N[源]^0.5`，归一后在源与桶的交集中均匀抽窗。CDF 在训练设备上一次构建，空子桶不分配质量。整库缺失或低速后退、左移、右移任一核心桶为空时阻止默认训练。无跨片拼接、倒放、关节插值混合或二次按片重抽。

[抽样审计](../../../data/amp_fusion/v1/audit.json)给出理论 WR/MD 为 35.2031% / 64.7969%，实测 **70,582 / 129,418**，即 **35.291% / 64.709%**。12 桶最大偏差 **0.119 个百分点**，低于 0.5 的验收线。单片最高 5.3085%。同种子全窗均匀对照 WR/MD 为 24.886% / 75.114%。低速左移的 WR 仅 34 窗，MD 有 2237 窗。该结果证明数据覆盖增多，实际策略效果仍需评测。

本地输入和 `--fetch-md` 两条制备路径指纹均为 `64e82a7f989bb051f5a75ddfedf40f28bafff98b3d8675aef6887152661cbb98`。可移植清单只存相对路径，加载时同时检查内容、文件和版本。Git 索引中实际存储的实体文件也按清单独立验过。

## 3. 配置、算法与奖励

### 配置差异

| 项目 | 起始提交的 AMP | Fusion 方案 B |
|---|---|---|
| 专家 | PHP 100 + WR 17 或仅 WR，按片抽样 | WR 17 + MD 151，分层窗或均匀窗 |
| D 输入 | 2 × 70 = 140，29 关节及掌心和踝 | 4 × 58 = 232，去腕关节，腕根和踝 |
| D 网络 | 1024 / 512 / 256 | 512 / 256，ReLU，标量线性输出 |
| 优化 | 判别器与 PPO 共用 Adam | 两套 Adam，D 固定学习率，参数及梯度隔离 |
| 回放和正样本 | 100,000 负例容量，预载 200,000 帧对 | 131,072 负例容量，索引全部 29,714 个真实窗 |
| 风格单步上限 | 0.30 × 0.30 = 0.090 | 0.30 × 0.02 × 4.0 = 0.024 |
| 控制 | CmdV4 定时换令 | 75% 普通，25% 先执行无重置换令序列 |
| RSI | 50% 请求，弱方向定向 | 仅普通回合抽签 50%，所有纯方向按速度匹配 |
| 任务奖励 | 平面跟踪 1.0、抬脚 0.5、足滑 −0.25 | 双尺度跟踪 1.5、正向抬脚 0、足滑 −0.30、足底高度偏差 −1、低速持续双脚离地 −1 |

保留 Rev10 29 执行器，物理步长 0.005 s，decimation 4，控制 50 Hz，单回合 20 s。目标位置 `q_default + 1.0 × action`，无额外裁剪。初始化时验证关节顺序、零动作和所有正负 0.1 基向量、扫描坐标、时间和观测契约。

- Actor 输入依次为 torso yaw 前向高程 16×17、指令 3、投影重力 3、角速度 3、相对关节角 29、关节速度 29、上次动作 29，共 368。ELU MLP 256 / 128 / 128，输出 29 维均值，训练初始标准差 0.30。
- Critic 输入依次为基座线速度、角速度、投影重力、指令各 3，以及关节角、关节速度和上次动作各 29，共 99。同宽 ELU MLP 输出标量价值。Actor、Critic 各用原有经验归一化。
- 额外无噪声组 `fusion_amp` 提供原始 35 维状态和独立 3 维命令。每帧取 23 个非腕关节绝对角，左右腕 roll link 和左右踝 roll link 原点相对 pelvis 的局部坐标共 12 维。专家用 FK、策略用干净 link frame。共同在四帧内部计算 23 维 dq，两端单边、内部中心，按 `[q,dq,endpoints]` 排列再按时间展平。仅 D 使用 60 ms 历史。无指令、相位、全局高度、来源或未来状态标签进入 D，策略仍控制所有手腕关节。

### 每轮如何更新

1. 先缓存决策时状态和指令，再执行动作。三次有效转移构成第一窗。切换指令和跨 rollout 保留历史。done、timeout、显式复位代数变化和无效帧只清对应行。自动重置的返回姿态不充当终帧。
2. 每轮采集 24 步，冻结 D 和其统计。首轮尚未初始化或窗未满时仅给 0.70 倍任务奖励。只将有效、未标准化、已断开计算图的窗口入池。PPO 用 Adam，初始学习率 0.001，目标 KL 0.01，自适应学习率，5 epoch × 4 minibatch，clip 0.2，熵系数 0.005，价值系数 1，γ 0.99，λ 0.95，梯度范数上限 1。
3. 每轮由真实示范和回放池各抽 8192 窗。以两类等量原始样本的所有帧更新共享 58 维 RMS 一次，共 65,536 帧。标准化后截到 ±10。D 每轮 4 次更新，每次正负各 2048，Adam 学习率 0.0001，梯度裁剪 1。GP 对归一化专家输入副本求梯度，与 PPO 独立。设计参考 Legged Lab 的[四帧环境](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/src/legged_lab/tasks/amp/config/g1/env_cfg.py)和[判别器](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/src/legged_lab/algorithms/rsl_rl/amp/discriminator.py)。

```text
L_D = 0.5 × [mean((D(expert) − 1)²) + mean((D(policy) + 1)²)]
      + 10 × mean(||∇expert D(expert)||²)
style_raw = max(0, 1 − 0.25 × (D(policy) − 1)²)
r_task_step = 0.02 × Σ weight_i × term_i
r_step = 0.70 × r_task_step + 0.30 × 0.02 × 4.0 × valid_scored × style_raw
```

Isaac 已计算 `r_task_step`。按 `[N,1]` 混合后只在 PPO 内处理一次 timeout bootstrap。通用 Runner 的环境回报为任务诊断，训练实际混合值看 `Fusion/mixed_reward`。上限反映量纲，不能代替实测的风格占比。设 `style_scale=0` 保留 0.70 倍任务、RSI 与 D 更新。

### 完整任务奖励

以下为乘 dt 和 0.70 之前的权重。[完整解析表](fusion_reward_table.json)列出前后函数、参数、实体选择器及差异。该表用本机 Isaac Lab 配置类和管理器项定义在场景替身上生成，云端检查脚本会再导出注册配置。零权重禁用，27 个定义中 26 项默认生效。

| 项目 | 旧 AMP | Fusion | Fusion 函数 |
|---|---:|---:|---|
| track_lin_vel_xy_exp | 1 | 1.5 | dual_speed_tracking |
| track_ang_vel_z_exp | 1 | 1 | track_ang_vel_z_world_exp |
| lin_vel_z_l2 | -1 | -1 | lin_vel_z_l2 |
| ang_vel_xy_l2 | -0.05 | -0.05 | ang_vel_xy_l2 |
| energy | -0.001 | -0.001 | joint_power |
| dof_acc_l2 | -2.5e-7 | -2.5e-7 | joint_acc_l2 |
| action_rate_l2 | -0.01 | -0.01 | action_rate_l2 |
| undesired_contacts | -1 | -1 | undesired_contacts |
| body_orientation_l2 | -2 | -2 | body_orientation_l2 |
| flat_orientation_l2 | -1 | -1 | flat_orientation_l2 |
| termination_penalty | -200 | -200 | termination_penalty |
| feet_slide | -0.25 | -0.30 | feet_slide |
| feet_force | -0.003 | -0.003 | excess_foot_load |
| feet_too_near | -2 | -2 | feet_too_near |
| feet_stumble | -2 | -2 | feet_stumble |
| dof_pos_limits | -2 | -2 | joint_pos_limits |
| joint_deviation_hip | -0.15 | -0.15 | idle_posture |
| joint_deviation_arms | -0.1 | -0.1 | idle_posture |
| joint_deviation_legs | -0.05 | -0.05 | idle_posture |
| ankle_torque | -0.0001 | -0.0001 | joint_torques_l2 |
| ankle_action | -0.001 | -0.001 | joint_action_l1 |
| hip_roll_action | -0.3 | -0.3 | joint_action_l1 |
| hip_yaw_action | -0.2 | -0.2 | joint_action_l1 |
| feet_y_distance | -2 | -2 | feet_y_distance |
| foot_clearance_reward | 0.5 | 0 | foot_clearance_reward |
| foot_clearance | — | -1 | feet_clearance |
| flight_low_speed | — | -1 | flight_low_speed |

平面跟踪令 `e` 为 yaw 系速度减指令，项值 `0.5 exp(−||e||²/0.35²) + 0.5 exp(−||e||²/0.50²)`。含权重但未乘 dt 和任务占比时，从站住到完美跟踪的增益在 0.3 m/s 下约 0.617，在 0.5 m/s 下约 1.127。四向同式。低速腾空项仅在平面指令幅值 0.10–0.75 m/s、偏航指令绝对值小于 0.35 rad/s、两脚空中计时均大于 0.06 s 时为 1。纯侧移关闭旧踝距带，髋部项和其余奖励保留。

#### 足部奖励更新

根据后续实测反馈，Fusion 对旋转、侧移和后退时的擦地作两处调整。用户指定的 0.10 m 目标覆盖最初任务书中不设固定抬脚高度的要求。动作数据、AMP、旧 CmdV4 与五阶段训练配置不变。

- `feet_slide` 惩罚幅度增加 20%。沿用接触历史中力模长超过 1 N 时的踝部质心水平速率和，零指令时也生效。
- `foot_clearance` 按 [Unitree 平地奖励](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/tasks/velocity/mdp/rewards.py#L122-L154) 计算。令 `a = 1[‖cmd_xy‖₂ + |cmd_wz| > 0.1]`，加权后为 `−a × Σ脚 |h − 0.10| × ‖v_xy‖₂`。两脚求和，采用世界系水平速度，不按接触或相位筛选。纯转向也可触发。单脚贴地以 0.5 m/s 移动时贡献 −0.05，达到目标高度时贡献 0。抬得过高也有代价。

[G1 足底测点](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_g1/xmls/g1.xml#L84-L135) 在左右踝滚转连杆局部坐标均为 (0.04, 0, −0.035) m。将偏移旋转到世界系得到 r，测点离地高度取连杆原点高度加 r 的竖直分量，再减环境原点高度。测点速度为连杆原点速度加 ω × r，包含转脚贡献。当前仅支持平地。用本地 Isaac Lab 配置类、四元数运算和 4096 个合成环境验证了指令门控下的转动代价。另用 256 组 Rev10 随机姿态和速度与 MuJoCo 点雅可比对照，未加权代价最大绝对误差低于 7 × 10⁻⁸。

零指令关闭新项，原有静止姿态和足滑惩罚继续生效。单点速度接近零时，绕该点旋拧仍可能漏检。正式验证要对比双向原地转向、后退、侧移、站立和前进的足滑、单支撑占比、步频和跟踪误差，避免用双脚腾空率代替抬脚质量。旧 Fusion 权重可以直接采用新足部奖励续训。

## 4. 命令和参考状态初始化

管理器 `base_velocity` 同时服务策略、奖励和日志。全局范围 vx 为 [−0.7, 1.5] m/s，vy 为 [−0.7, 0.7] m/s，wz 为 [−1.57, 1.57] rad/s。普通命令保持时间随每环境累计 492,000 控制步从 5–10 s 线性缩至 2–5 s。普通抽签依次为站立 15%、前进 20%、原地转向 15%、微调 10%、混合 20%、纯后退 10%、纯左移和右移各 5%。纯后退和侧移幅值按 50% 均匀 0.15–0.50、25% 固定 0.50、25% 均匀 0.50–0.70 m/s 取样。

每次真正的 reset 独立抽 25% 进入序列，先零指令 1.5–2.5 s，三种计划等概率。平移段 2–3 s，后退和侧移 0.2–0.6 m/s，前进 0.4–1.0 m/s，转向 0.5–1.2 rad/s，左右等概率。每个环境分别按控制步计时，完成后回到普通换令。换令不写机器人状态，保留自然支撑与 D 历史。

| 计划 | 顺序 |
|---|---|
| A | 后退 → 停 1–2 s → 侧移 |
| B | 前进 → 停 0.5–1.5 s → 后退 → 停 1 s |
| C | 侧移 → 反向侧移 → 转向 1–2 s → 前进 |

普通回合以 0.5 概率请求 RSI。纯方向要求持续同类、瞬时主轴同向，从平滑主轴速度差 ±0.10 m/s 内随机取帧，空时扩到 ±0.20，再空保留普通复位。站立和原地转向匹配对应类别。混合和微调在 vx 区间抽至多 64 个候选，要求平面欧氏误差 ≤0.10 或 0.20 m/s，对应 yaw 误差 ≤0.20 或 0.35 rad/s，明显平移时另检查瞬时速度同向。有限抽样可能漏掉少数可用帧，避免每个请求扫描全库。保留随机 xy 和 yaw，在同一旋转下写入 root link 姿态、速度及全关节状态，首步屏蔽 action rate。序列、定时换令和 Play 均不触发 RSI。

**真实库、CPU 复位夹具，seed 42，100,000 次 reset**　普通 75,161 次，序列 24,839 次。请求 37,661，命中 32,063，其中放宽命中 3,445。实际初始化比例 32.063%，请求命中率 85.136%。站立 5598/5598、前进 7684/7684、转向 5494/5494、后退 3750/3750、左移 1799/1799、右移 1858/1858、微调 3637/3796、混合 2243/7682。普通抽签率、实际步数、专家比例和初始化率应分开解释。此处命中仅表示找到可写入的参考帧。

## 5. 评测与存档

每次采集按实际出动作时的命令归因，切换步不记到下一条指令。`Commands` 分开记录 reset、timed 和 sent，`Sequence` 记录计划开始、完成、打断、各段首秒进度和换令前支撑。`RSI` 记录请求、命中和放宽。`Fusion` 按方向及首秒/稳态记录有符号速度、平面 RMSE、跟踪、风格、髋部代价、足滑和跌倒，另记 D、有效窗、RMS、两库、各桶、各片及最大单片占比。`Perf/total_fps` 和 GPU 计数由 Runner 提供。训练统计中的终止步保留事件和奖励，排除自动复位后的速度。

新旧 Play 同用确定性均值、同一地面、种子 42、关闭推扰与观测噪声。28 个场景每个默认 32 份。脚本同时核对 manager、归一化前 Actor 指令和实际奖励函数读取的指令。比较前检查场景协议、初态、动力学、命令哈希和筛查设置。分别输出 JSON、控制台表格与可选 NPZ。固定机位可人工检查。起步前失败、无效状态、首次 done 和 timeout 进入统计，截断此后的轨迹，分母保留全部副本。

- 测试从 2 s 零令起步，包含四向 0.25、0.30、0.45、0.50 m/s，前进 1.0 和附加高速 1.5 m/s、站立、原地双向转动、直接前后或左右换向、后退转 90° 后侧移、刹停后微调。固定序列用于评测，不能据此声称单步速度在训练中未见。
- 起步时间按 0.30 s 滑窗均速首次达到目标 50% 的窗口结束计。分列首秒进度、稳态有符号速度、正交漂移、偏航和固定初始朝向投影。刹停记录全停步期最大超调、停稳时间、停稳距离和后续漂移。停稳要求 0.30 s 窗内平面均速模小于 0.10 m/s，偏航绝对角速度均值小于 0.20 rad/s。
- 评测接触采用 10 N 和两帧去抖，记录原始腾空、足滑、单/双支撑、同步落地、步频、步长、躯干角速度、动作变化及腕速。直接换向按换令前支撑分层，空组 N/A。专家数据没有真实接触力，未将 FK 推断当作实测。
- 后退、左右侧移各 0.3/0.5 共六组，初筛要求存活、稳态沿令 70%–130% 且正交均速绝对值 ≤0.10 m/s，每组目标 ≥24/32。对比前进 0.5 和 1.0 的 RMSE、足滑、跌倒、腾空和同步落地。按最弱方向和前进退化共同筛选，跨配置不比较总 reward。
- checkpoint 保存策略与价值网络、归一化、D 与 RMS、两个优化器、方法与训练契约、命令课程累计步、`iter`、`infos`。恢复用 `weights_only=True`。按后续要求，仅允许 `fusion_contract.rewards` 不同。环境奖励由当前配置决定，差异写入 `params/fusion.yaml` 的 `resume_reward_changes`。其他训练契约字段仍严格匹配，包括任务与风格混合系数。方向统计按当前奖励名称选择列，删去的监测项按零贡献处理。新仿真重新累积窗口和负例，恢复后的首帧与之前的 rollout 不相连。Play 只恢复推理需要的模型与归一化，不恢复 D 优化器。

## 6. 验证记录和仍需验证的项目

Windows，Python 3.10.11，PyTorch 2.12.0+cpu。PyArrow 18.1.0 仅在独立的离线工具目录使用。下面所有 CPU 结果都不包含物理接触仿真。

| 检查 | 结果 |
|---|---|
| 修改前 `python -I -S scripts/check_repo.py` 和全量 unittest | 288 个 Python 文件，34 个注册，原 154 项通过 |
| 修改后同一静态检查 | 309 个 Python 文件，36 个注册，包含 12 个基线、2 个旧 AMP 和 2 个 Fusion。两份 URDF 各 35 个网格，5 份动作选择和 11 个旧 NPZ CRC 通过 |
| `python -B -m unittest discover -s scripts/tests` | **195/195**，其中原 154 项保持通过 |
| `python -B -m unittest discover -s scripts/tests -p 'test_amp_fusion*.py'` | **41/41**，数据 12、环境 8、学习与存档 11、评测 10 |
| 真实数据重建、20 万抽样、10 万复位 | `--md-root` 和 `--fetch-md` 均通过。两个 MD 输入、17 个 WR 输入及缓存按 Git 暂存内容复核 |
| 完整尺寸 CPU 冒烟 | 真实专家库，合成 32 环境 × 24 步 × 20 轮，随后恢复再跑 2 轮。首段 15,360 步耗时 16.730 s，约 918 合成步/s。最终分类 MSE 0.029398、原始 GP 0.007374、D 总损失 0.103140、PPO 总损失 −0.048919。仅供复现代码路径 |
| 存档一致性 | 额外测试实际 `Runner.learn` 周期和最终存档，6 步/轮，第 2 轮恢复到第 4 轮，文件名、迭代和控制步一致。拒绝非 Fusion 模型和不兼容配置。无数据 Play 和 368 维 TeacherAdapter 归一化与动作通过 `atol=rtol=1e-5` |
| 跨奖励续训 | CPU 完整尺寸判别器与真实专家库，使用合成环境步。修改足滑权重、增删奖励、调整参数并重排后恢复，核对两个优化器、模型、归一化、课程和轮次，完成更新、另存和再次恢复。同步修改任一其他训练契约字段仍被拒绝 |
| 命令和配置 | 在缺失 Kit 依赖用替身的环境中运行本地 Isaac Lab 配置及管理器定义，做配置隔离、复位、动作探针和短时钟验证。32 个未模拟跌倒的环境执行 48 步，A/B/C 为 12/12/8，共完成 32 个计划、148 段 |
| 同协议评测 | 28 × 32 理想合成场景有效 390,400 控制步。异常截断、支撑分组、刹停、归因、角度跨界、对照拒绝、无覆盖输出和镜头测试通过 |
| 脚本 | `bash -n scripts/tools/smoke_amp_fusion.sh` 与执行手册 11 段 Bash 语法通过，`git diff --cached --check` 通过 |
| Isaac Lab 实际入口 | 旧 `check_amp_configs.py --headless` 和新 `check_amp_fusion_configs.py --headless` 均因 `ModuleNotFoundError: isaaclab` 无法启动。GPU 物理冒烟、实景 Play、实景新旧回归和真实模型对照未完成 |

本机未找到可确认的旧自然步态 AMP checkpoint。旧路线的源码隔离、注册与 CPU 回归有验证，所有旧任务的物理运行能力仍需在已安装 Isaac Lab 的机器确认。没有进行实机控制、越障、上下台、视觉蒸馏或长时间训练。

## 7. 云端建议与命令

建议先执行以下命令。无需重做数据制备。完整的[制备、冒烟、追加两轮、正式续训、回放、旧模型配对评测及消融命令](stage1a_amp_fusion.md)使用独立输出和锚定的模型选择。

```bash
conda activate isaaclab
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash scripts/tools/smoke_amp_fusion.sh
```

通过冒烟并保存旧模型评测后，由实验负责人选择时间从头启动。

```bash
bash train.sh --task Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0 \
  --headless --num_envs 4096 --max_iterations 20500 --seed 42 --run_name fusion_foot_clearance
```

默认预算 2,015,232,000 个控制步样本。32 环境 CPU 测试中的三块窗口缓冲合计 143.0 MiB。4096 环境按 float32 估算约 229.3 MiB，仅包括本轮窗口、回放池和专家窗。仿真场景、PPO、梯度及临时张量另计。显存不足先改 2048，记录实际采样量。单卡训练，未启用 DDP。

优先检查 2k、5k、10k 和 20.5k 的六个弱方向场景。若定向 RSI 能维持 1–3 s 而无 RSI 起步失败，再考虑增加序列。若正确方向运动时风格下降足以抵消跟踪收益，再单独调风格系数。注意 WR 小桶的反复抽取、混合指令匹配不足、手腕缺少 D 监督和前进质量回退。归因优先比较同数据全窗均匀，其次关闭序列，并报告有效 RSI 比例。平地虚拟刹停线不代表策略具备台边感知或越障安全能力。
