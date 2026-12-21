# Composable Parkour · Stage 1A 开发报告

2026-12-21 · Windows 工作区 · [操作指南与完整命令](stage1a_amp.md)

**当前状态**　CmdV4 增加纯后退和纯侧移指令，并在命中参考状态初始化（RSI）时匹配对应方向。新增 `--amp_dataset`，可选 `mixed`（默认，100 条 PHP 加 17 条 WalkandRun）和 `walkandrun`（仅 17 条 WalkandRun）。沿用 50% RSI、适配 G1 的 24 项非周期奖励加原抬脚奖励、原 Actor/Critic 接口及 TienKung-Lab 风格的 LSGAN 和联合 Adam。风格系数 0.3，任务混合权重 0.7，风格贡献每步上限 0.09。可从采用相同 117 条混合库和 TK24 奖励的 CmdV3 断点续训。已验证采样与更新链路，后退、侧移及前进表现需在 Isaac Sim 验证。

## 1. 基线与文件清单

### 协作分工和要求优先级

| 负责人 | 职责 |
| --- | --- |
| ChatGPT | 技术路线、算法设计、实验分析、报告审查及下一阶段任务制定 |
| 本地 Codex | 代码实现、检查、测试及开发报告 |
| 用户 | 正式训练安排、观察效果及关键研究决策 |

用户的直接要求与 Markdown 文件冲突时，执行用户的最新要求，在开发报告中记录差异及影响。此次保留总路线和两版任务书的原文。

### 本次按用户要求调整的内容

| 原文或原实现 | 实际执行与影响 |
| --- | --- |
| 任务书将阶段文件放在总路线同级 | 总路线单独留在 `docs/composable_parkour/`。两版任务书、操作指南和本报告移至 `G1_Stage1A/`。同步修正交接文档和开发文档的链接。 |
| v2、v3 建议继承原 OmniLoco 并沿用 PPO 任务奖励 | 延续用户此前要求，AMP 采用独立环境和奖励配置。原 PPO 使用自己的任务 ID。 |
| 路线图和两版任务书规定高程 527 维、Actor 623→29，要求可替换原 Stage 2 教师 | 按用户最新澄清保留 `torso_link` 挂点，仅移除躯干后方射线。AMP 高程 272 维、Actor 368→29。原 Stage 2 配置和原 PPO 均保持 623 维。新教师不能直接替换旧权重。 |
| 前版只训练 WalkandRun | 按用户要求恢复混合库，判别器、专家采样和 RSI 均覆盖 PHP 100 条与 WalkandRun 17 条。数据原件和清单保持不变。 |
| CmdV3 未给纯后退及纯侧移单独分配概率，RSI 全库均匀抽取 | 按用户要求增加后退和侧移的指令及初始化占比。具体概率、速度分布和三选一匹配由CmdV4 实现确定。判别器专家预载、奖励及评测指令不变。 |
| 前版只允许混合库 | 根据用户要求恢复 WalkandRun 单库作为可选实验。数据源同时作用于判别器专家预载与 RSI。保留 CmdV4 的采样、奖励和网络，切换动作库时重新训练。 |
| Preflight 保留 14 项，前版再加抬脚奖励 | 按用户 12 月 21 日的最新要求，使用天工行走奖励的 24 个非周期项，针对 G1 的关节、足间距、静止腿姿和执行器适配，并保留原抬脚奖励。不添加步态相位。 |
| v3 初版采用 BCE、log 风格奖励和 134 维帧对 | 用户先指定风格系数 0.15，随后明确选择完整对齐 TienKung 的 0.3 与 0.7。前一系数不再参与任何计算。G1 判别器改用 140 维帧对，移除速度覆盖门控，任务奖励及指令生成仍沿用 G1 配置。 |

前版在 `b01c8ea` 基础上按 Preflight 第 1 节和用户补充要求完成指令课程、日志、测试，并将 117 条行走动作随 Git 分发。保留躯干前向 272 点、14 项任务奖励、0.002 风格系数和原网络。训练机联调、正式训练和选模均未执行。

### 文件范围

最初开发基线为 `main` 的 `da29622c778c637ebedaf528617f7fb9d8a68b0b`。下表列出累计内容。测试权重只写入临时目录，保留所有历史实验。

| 变动 | 文件及用途 |
| --- | --- |
| 修改 | [G1 注册表](../../../source/instinctlab/instinctlab/tasks/locomotion/config/g1/__init__.py) 增加独立训练与 Play 注册，两条路线均以字符串按需解析。旧 ID 仍指向原类，保留旧环境类的按需导入接口。 |
| 修改 | [算法导出](../../../source/instinct_rl/instinct_rl/algorithms/__init__.py) 导出 `OmniLocoAmpPPO`，供 Runner 的 `getattr` 查找。沿用普通类名，避开现有带冒号的动态导入分支。 |
| 修改 | [仓库检查](../../../scripts/check_repo.py) 移除旧环境导入替身，要求两条路线均能独立注册。 |
| 新增 | [独立训练及 Play 环境](../../../source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_amp_env_cfg.py) 与 [Runner 配置](../../../source/instinctlab/instinctlab/tasks/locomotion/config/g1/agents/omni_loco_amp_cfg.py) |
| 新增 | [特征契约](../../../source/instinct_rl/instinct_rl/amp_features.py)、[动作库与分层采样](../../../source/instinct_rl/instinct_rl/amp_motion.py)、[派生算法](../../../source/instinct_rl/instinct_rl/algorithms/omni_loco_amp.py) |
| 新增 | [数据审计](../../../scripts/tools/audit_amp_motions.py)、[双路线配置验收](../../../scripts/instinct_rl/check_amp_configs.py) |
| 新增 | [仿真评测入口](../../../scripts/instinct_rl/eval_amp_loco.py)、[指令协议、指标与采集过滤](../../../scripts/instinct_rl/amp_eval_utils.py) |
| 新增 | [AMP 行走奖励函数](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_rewards.py) 与 [独立奖励和注册测试](../../../scripts/tests/test_amp_rewards.py) |
| 新增 | [动作测试](../../../scripts/tests/test_amp_motion.py)、[算法与接口测试](../../../scripts/tests/test_omni_loco_amp.py)、[评测测试](../../../scripts/tests/test_amp_eval.py) |
| 新增 | [使用指南](stage1a_amp.md) 和本报告 `docs/composable_parkour/G1_Stage1A/stage1a_amp_report.md` |
| 新增 | [指令课程](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_commands.py) 和 [课程测试](../../../scripts/tests/test_amp_commands.py) |
| 新增 | [RSI 重置](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_rsi.py) 和 [RSI 测试](../../../scripts/tests/test_amp_rsi.py) |
| 新增 | [最小二乘判别器及在线归一化](../../../source/instinct_rl/instinct_rl/amp_lsgan.py)、[判别器测试](../../../scripts/tests/test_amp_lsgan.py)、[与 TienKung 源码逐项比较](../../../scripts/tools/compare_tienkung_amp.py) |
| 本轮数据源选项 | `train.py`、`cli_args.py`、`check_amp_configs.py`、`audit_amp_motions.py`、`agents/omni_loco_amp_cfg.py`、`amp_features.py`、`amp_motion.py`、`omni_loco_amp.py`、`test_amp_motion.py`、`test_omni_loco_amp.py`、动作库 README、指南和本报告。 |
| 前版 CmdV4 修改 | `amp_commands.py`、`amp_motion.py`、`amp_rsi.py`、`omni_loco_amp_env_cfg.py`、`omni_loco_amp.py`、`audit_amp_motions.py`、`check_amp_configs.py`、`test_amp_commands.py`、`test_amp_rsi.py`、`test_amp_rewards.py`、`test_omni_loco_amp.py`、动作库 README、指南和本报告。 |
| 前版混合库修改 | `amp_features.py`、`amp_motion.py`、`omni_loco_amp.py`、`agents/omni_loco_amp_cfg.py`、`audit_amp_motions.py`、`check_amp_configs.py`、`test_amp_motion.py`、`test_amp_rsi.py`、`test_omni_loco_amp.py`、动作库 README、指南和本报告。 |
| 前版奖励修改 | `omni_loco_amp_env_cfg.py`、`amp_rewards.py`、`check_amp_configs.py`、`test_amp_rewards.py`、指南和本报告。新增[天工与 G1 奖励对照工具](../../../scripts/tools/compare_tienkung_rewards.py)。 |
| 前版 LSGAN 修改 | `amp_features.py`、`amp_motion.py`、`omni_loco_amp.py`、`omni_loco_amp_env_cfg.py`、`agents/omni_loco_amp_cfg.py`、`check_amp_configs.py`、`audit_amp_motions.py`、`test_amp_motion.py`、`test_omni_loco_amp.py`、指南和本报告。 |
| 修改 | [行走监控](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/loco_metrics.py) 采用 AMP 命令项提供的分箱范围，原 PPO 保持原分箱 |
| 新增 | [动作包和数据来源](../../../data/amp_locomotion/README.md)、[校验清单](../../../data/amp_locomotion/manifest.tsv)及 117 个 NPZ |

交接文档、研究路线与任务书保留在本地。按用户要求，训练用动作数据现已纳入 Git。原始下载缓存、训练日志和模型不随 Git 上传。

## 2. 路线隔离与接口

| 项目 | Baseline | Composable Parkour |
| --- | --- | --- |
| 训练 | `Instinct-Unified-OmniLoco-G1-v0` | `Instinct-Unified-OmniLoco-AMP-G1-v0` |
| 回放 | `Instinct-Unified-OmniLoco-G1-Play-v0` | `Instinct-Unified-OmniLoco-AMP-G1-Play-v0` |
| 实验目录 | `g1_unified_omni_loco` | `g1_unified_omni_loco_amp` |
| 算法 | 原 PPO | 训练用 OmniLocoAmpPPO，Play 用原 PPO 加载策略 |
| 专家数据 | 无 | 仅开启风格奖励的训练需要 |
| 高程图与 Actor | 躯干全图 527 点，623→29 | 躯干前向 272 点，368→29 |
| 下游 | 原五阶段保持可用 | 本轮到 Stage 1A 为止 |

AMP 自己定义场景、动作、指令、Actor/Critic 和判别器观测、奖励、重置、推扰、终止与监控。训练配置直接派生自 Isaac Lab 的 `ManagerBasedRLEnvCfg`，Play 只复用新的 AMP 环境，运行类直接派生自项目的 `InstinctRlEnv`。两者都不依赖 `flat_env_cfg.py`、`omni_loco_env_cfg.py` 或旧 OmniLoco Runner。训练复用 PPO 更新接口，独立设置优化器和熵系数。共享底层 G1 Rev10 资产、执行器、归一化、PPO、`OnPolicyRunner` 和训练脚本。旧环境与 Stage 2–5 训练配置没有改动。AMP Play 关闭观测噪声及随机推扰，定量对照时也对旧 Play 应用这两个设置。

仿真周期 0.005 s，decimation 4，控制周期 0.02 s，回合 20 s。15% 站立。纵向速度 [−0.5, 1.5] m/s，横向 [−0.5, 0.5] m/s，偏航 [−1.5, 1.5] rad/s。禁用 heading 指令。动作按独立的 `G1_JOINT_ORDER` 排列，与 `OMNI_LOCO_JOINT_ORDER` 逐项对齐，关节目标为默认姿态加 1.0 倍动作，不在关节动作项另做裁剪。保留关节顺序、正负动作探针、指令、控制周期和执行器检查。运行时另校验 AMP 的挂点、航向对齐、射线数及每条射线的局部坐标。

### CmdV4 指令课程

每次重置或到期只抽一个类别。机体系指令在采样时直接写入，覆盖父类独立的站立采样。原 PPO 继续使用前向上限 1.0 m/s、固定 10 s 和 15% 站立。

| 类别 | 概率 | 组内生成规则 | CPU 种子 42 抽取 100,000 次 |
| --- | ---: | --- | ---: |
| 站立 | 15% | 三轴全零 | 15,039 |
| 纯前进 | 20% | 一半等概率选 0.5、0.8、1.0 m/s，一半在 0.11～1.5 m/s 均匀采样。横移和偏航为零 | 20,076 |
| 原地转向 | 15% | 线速度全零，左右等概率，偏航幅度 0.35～1.5 rad/s | 14,731 |
| 低速微调 | 10% | vx ∈ [−0.3, 0.5]、vy ∈ [−0.3, 0.3]、偏航 ∈ [−0.5, 0.5] | 9,990 |
| 全向混合 | 20% | 按全范围独立均匀取各分量 | 20,203 |
| 纯后退 | 10% | 仅 vx 为负 | 10,057 |
| 纯左移 | 5% | 仅 vy 为正 | 4,918 |
| 纯右移 | 5% | 仅 vy 为负 | 4,986 |

新增三类均不带偏航，75% 的速度幅值在 0.15～0.50 m/s 均匀抽取，25% 固定为评测速度 0.50 m/s。对应的 20 个百分点取自纯前进 10、低速微调 5、全向混合 5。低速和混合中，若平移速率 <0.1 且偏航幅度 <0.35，则沿 vx 原方向额外偏移 0.11 m/s，零值取正向，避免落入 AMP 静止分层。实测发送的八类计数与表中一致，前向超过 1.0 m/s 的有 8,525 条。三个常用纯前进点依次为 3,365、3,447、3,256 条。采样器统计不能代表跟踪效果。

令 p = min(累计控制步数 / 492000, 1)，每次抽取的新时限均匀分布于 [5−3p, 10−5p] 秒，已发出的指令保留至重置或到期。分母为 20,500 × 24，可通过 `env.commands.base_velocity.curriculum_steps` 配置，不乘并行环境数，不随短跑长度变化。实际存盘字段 `command_curriculum` 含控制步数、计划步数和初末时限。加载后按恢复进度只重抽新场景的首批时限，保留已匹配的指令和重置姿态，配置不匹配时报错。训练恢复会先验证 LSGAN 版本及专家库统计。

`Train/Commands/` 下 `reset/*`、`timed/*` 分别记录两种来源的八类计数，在动作首次使用时记一次，防止初始化多次 reset 重复统计。`sent/*` 按每个控制步的未归一化真实指令统计三轴均值、极值、常用点、高速及各组占比。微调与混合取值有交集，保留抽样标签区分。这套统计和存档在风格系数为零时也生效。原架构的命令覆盖和跟踪监控在 AMP 下使用完整速度范围。

### 前向高程图

- 扫描器仍挂载于 `{ENV_REGEX_NS}/Robot/torso_link`，随躯干 yaw 转动。保留原 0.1 m 间距、横向 ±0.8 m 和 50 Hz 更新频率。将前后跨度从 3.0 m 缩短为 1.5 m，网格中心前移 0.75 m，覆盖 x ∈ [0, 1.5] m。仅生成保留的射线。
- 扫描面积从 4.8 m² 减半到 2.4 m²。网格包含两端，保留 x=0 这一列的 17 点。原 31 × 17 中移除 15 × 17 = 255 点，剩 16 × 17 = 272 点。Isaac Lab 的 `xy` 顺序使 x 变化最快，展平前对应 `[17, 16]`。与原网格的对应关系是 `full.reshape(17, 31)[:, 15:]`，不能直接截取一段展平向量。
- 高程仍为躯干原点高度减去射线命中高度和 0.5 m，裁剪到 [−1, 1]。射线起点上移 20 m 不改变高度基准。Stage 1A 仅有平地，同帧各点高度理想情况下相同。前向区域仍可能包含相机视场外或被遮挡的点，未模拟相机投影、盲区或遮挡。
- 之前的 623 维 checkpoint 与新 Actor 首层、归一化统计和优化器形状不匹配。新版本从头训练。通用 `TeacherAdapter` 可按 368 维读取，新路线后续若复用原同坐标系的全图，应先逐行选取前向列，再拼接其余 96 维并用新教师的统计归一化。原 Stage 2 的 623 维教师和 3115 维 Hist5 学生均未修改。

## 3. 网络与优化

| 网络 | 输入，按拼接顺序 | 隐藏层 | 输出 |
| --- | --- | --- | --- |
| Actor | 高程 272、指令 3、投影重力 3、基座角速度 3、相对关节位置 29、关节速度 29、上一步动作 29，共 368 | 256 → 128 → 128，ELU | 29 维高斯均值，独立可学习标准差初值 0.30。推理用均值。 |
| Critic | 基座线速度、角速度、投影重力、指令各 3，相对关节位置、关节速度、动作各 29，共 99 | 256 → 128 → 128，ELU | 1 个价值 |
| Discriminator | 每帧 29 个关节角、29 个关节角速度、左右掌和左右踝相对骨盆的 12 个坐标，两帧共 140 | 1024 → 512 → 256，ReLU | 线性输出 D，目标为专家 +1、策略 −1 |

AMP 独立观测组为 `state(70) + command(3)`。后 3 维只用于指令日志。原 67 维骨盆与关节状态仍用于 RSI 和离线审计。D 的手端使用 `wrist_yaw_link` 旋转后的 G1 固定掌心偏置 (0.0415, ±0.003, 0) m，脚端为 `ankle_roll_link` 原点。专家通过物理 URDF 正向运动学重建，策略使用仿真刚体位置及四元数，两者都转换到骨盆局部坐标。Actor 和 Critic 保留各自的 `EmpiricalNormalization`，部署不需要 D。

- 保留 24 步、5 个 epoch、每个 epoch 4 个 minibatch。PPO 与判别器共用 Adam，初始学习率 0.001，目标 KL 0.01，三个参数组同步自适应。策略与价值网络、判别器主干、线性头的权重衰减依次为 0、0.001、0.1。PPO 裁剪 0.2，裁剪价值损失，价值系数 1，熵系数 0.005，γ=0.99，GAE λ=0.95。仅裁剪策略和价值网络的梯度，范数上限 1。
- 回放池非空时每轮共同更新 20 次。4096 环境 × 24 步 ÷ 4 得每个 minibatch 24,576 个策略对和同数专家对。浮点 32 位的 20 万专家对、10 万策略对及本轮原始帧对合计约 213 MiB，另需仿真、网络、梯度惩罚、优化器和 PPO 存储。实测显存与吞吐待云端验证。
- 判别器按单帧共享在线均值及方差，初值为 0 和 1，初始计数 1e−4。两帧各自用 (x−μ)/√(var+1e−4) 归一化，裁到 [−10, 10]。与[上游训练循环](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/rsl_rl/rsl_rl/algorithms/amp_ppo.py#L421)一致，每个小批量更新后按策略、专家的顺序合并本轮归一化和裁剪后的首帧统计。统计量以双精度保存在设备上。

## 4. 专家数据和覆盖

当前训练目录为 `data/amp_locomotion`。旧命令显式指定 `WalkandRun` 时，训练入口自动使用父目录。`--amp_dataset` 决定选择哪些子目录。`mixed` 校验两组数据，`walkandrun` 只检查并读取 17 条 WalkandRun，无需 PHP 目录。两种模式均校验动作格式并拒绝多路径拼接。显式 `--path` 的离线审计与可视化保留未裁剪的动作。训练预处理只修改内存数据。

PHP 的 94 条片段中共 2,606 帧出现踝俯仰或滚转角超出 Rev10 硬限位，共 2,747 个关节值，最大超限约 0.247 rad。重采样后先按 URDF 对 PHP 关节角限幅，再在每条片段内重新计算速度和正向运动学。RSI 与判别器共用限幅后的关节角、角速度，避免在重置时写入不可达姿态。WalkandRun 数据处理保持不变。

### 切换数据的依据与局限

按文件中全部帧等权，PHP 与 WalkandRun 的骨盆世界高度均值分别为 0.7438 m 和 0.7617 m。以下为旧版 BCE 分层采样的历史对照。当前 LSGAN 使用等片段概率和连续时刻插值。下表按采样累积分布相邻值之差加权，每对取两端的平均骨盆高度和双膝关节角。水平速度使用下述航向平滑估计。

| 专家池 | PHP 抽样占比 | 骨盆高度 | 双膝平均角 | 平均水平速率 |
| --- | ---: | ---: | ---: | ---: |
| 旧混合库 | 63.65% | 0.7597 m | 32.56° | 0.669 m/s |
| 历史 WalkandRun 单库 | 0% | 0.7631 m | 27.30° | 0.662 m/s |

历史 BCE 对照中的高度和膝角变化不能直接外推到当前 LSGAN。当前混合库经足地修正后的 RSI 候选帧骨盆高度中位数为 PHP 0.7515 m、WalkandRun 0.7762 m。判别器可见绝对关节角和速度，输入不含骨盆世界高度。上述数据支持检验屈膝风格的变化，无法单独确认半蹲跳跃的原因。对照时保留同样的种子、并行数和指令，重点观察 0.5、0.8、1.0 m/s 前进时左右脚是否交替支撑，以及双脚同时腾空的比例。

### 来源与处理

- PHP 官方 [motions-locomotion v1](https://github.com/amazon-far/php_parkour/releases/tag/training-motion-examples-v1) 来自现有 `php_parkour/` 缓存，清单版本 `c7c9ce3fc75a8754a7e403c58de3b6933254d01b`。[上游清单](https://github.com/amazon-far/php_parkour/blob/c7c9ce3fc75a8754a7e403c58de3b6933254d01b/release-assets.json)逐文件验证通过。压缩包 SHA-256 实测为 `2397220209b5ce32cd886340f5b12f62821f17e40bff0d2958b1a70295a08dcf`。36 列 qpos 的前七列为 xyz 与 wxyz，后 29 列按 `joint_names` 重排。
- 本地 `../../amp/AMP_mjlab/src/assets/motions/g1/amp/WalkandRun` 与同级 `AmpMimic` 中的 17 个文件逐个哈希相同，只用前者。数据没有关节名。依据导出脚本、G1 MJCF 及本仓 Rev10 URDF，逐帧验证 29 个父子刚体的相对位置和旋转，再以 URDF 关节名重排。本地独立 FK 复核最大位置分量误差约 1.81×10⁻⁶ m，最大旋转角差约 1.77×10⁻⁶ rad。17 个源文件按用户要求原样纳入动作包，上游未见单独的数据许可说明。
- 离线审计也支持显式指定带 `base_pos_w`、`base_quat_w`、`framerate` 和关节名的行走重定向文件。拒绝缺失、重名、非有限输入、异常跳变、障碍元数据与可识别的越障、起身文件。路径必须明确限定在行走数据内，名称过滤不能替代来源审核。
- 位置用米，角度用弧度。按片段统一四元数符号，非 50 Hz 数据按 20 ms 网格线性插值位置和关节角，姿态用最短弧 SLERP。线速度和关节速度用中心差分，端点单侧差分，角速度由相邻四元数相对旋转向量求得。全部转换至同一骨盆坐标约定。每个片段独立生成相邻帧对，无反放、跨片段拼接或控制步磁盘读取。

| 数据 | 轨迹 | 50 Hz 帧 | 片内状态对 | 有效间隔时长 |
| --- | ---: | ---: | ---: | ---: |
| PHP | 100 | 71,042 | 70,942 | 1,418.84 s |
| WalkandRun | 17 | 7,417 | 7,400 | 148.00 s |
| 合并 | 117 | 78,459 | 78,342 | 1,566.84 s |

以片内最多 41 个间隔即 0.82 s 的移动平均估计航向系速度，连续至少 0.4 s 才算持续覆盖。先把平面速度 ≥1.5 m/s 归入跑步代理，其余用 |偏航速度| ≥0.35 rad/s 区分转向。转向时速度 <0.2 m/s 归为原地旋转。非转向时速度 <0.1 m/s 归为静止，横速占优才算独立侧移，慢进与前进分界为 0.5 m/s。跑步分类只是速度代理。

| 混合库分层 | 总对数 | 持续对数 |
| --- | ---: | ---: |
| 静止 | 15,547 | 15,519 |
| 慢进 | 3,535 | 2,141 |
| 前进 | 7,930 | 6,346 |
| 后退 | 1,261 | 1,256 |
| 左移 | 505 | 492 |
| 右移 | 499 | 486 |
| 原地左转 | 199 | 0 |
| 原地右转 | 365 | 216 |
| 行进左转 | 12,764 | 12,252 |
| 行进右转 | 13,196 | 12,736 |
| 跑步代理 | 22,541 | 22,444 |

混合库速度直方图按左闭右开计数。给定分界点，首尾区间分别延至负无穷和正无穷。横速统计包含转弯，不能据此推断独立侧移覆盖。

| 量 | 分界点 | 从低到高的对数 |
| --- | --- | --- |
| vx，m/s | −0.5, −0.1, 0.1, 0.5, 1, 1.5 | 1252, 616, 16690, 5092, 22458, 10271, 21963 |
| vy，m/s | −0.5, −0.15, 0.15, 0.5 | 918, 9863, 57148, 9252, 1161 |
| 偏航，rad/s | −1.5, −0.35, 0.35, 1.5 | 3587, 18623, 34877, 17741, 3514 |
| 平面速率，m/s | 0.1, 0.5, 1, 1.5, 2 | 15772, 5191, 24313, 10525, 14935, 7606 |

上述分层用于覆盖分析和筛选后退、侧移 RSI 候选。审计工具中的旧版 BCE 权重仅供离线分析。训练不按命令对风格项或负样本降权，所有有效的同回合帧对都参与训练。

参照[上游动作加载器](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/rsl_rl/rsl_rl/utils/motion_loader.py)，训练启动时预载 200,000 个专家帧对。按所选动作库中各片段等概率抽取。单库每条 1/17，混合库每条 1/117。混合库中PHP 的理论占比为 100/117 ≈ 85.47%，WalkandRun 约占 14.53%。按片长 T 采样 t=max(0,U×T−0.04)，U 在 [0,1) 均匀分布。对 t 及 t+0.02 s 按上游时间映射做片内线性插值。极短片段限制在本片尾帧。预载不会增加独立原始动作的时长。

## 5. AMP 数据流与损失

### 训练时的参考状态初始化

1. 训练算法按 `--amp_dataset` 加载动作，并把同一个动作库交给 AMP 环境。向量包装器探测接口时尚未挂接动作库，Runner 在首次决策前重新重置所有环境，此时 RSI 已生效。Play、评测、原五阶段和风格系数为零的 PPO 对照都不使用 RSI。
2. 每个重置环境独立按 `env.rsi_probability` 抽取，默认 0.5，支持 0 到 1。命中后读取本次重置的新指令。纯后退、纯左移、纯右移选取同方向的动作，其他指令在所选库的片内起点中（混合库 78,342 个，单库 7,400 个）按帧均匀抽取。定时换令时不重置机器人。判别器专家预载独立于 RSI。
   - 定向候选须在同一片段内连续同类至少 0.4 s，且起点的瞬时骨盆速度在航向系内沿目标轴占优、符号正确。后退 1,245 帧、左移 487 帧、右移 484 帧。随机抽 3 帧，选择与指令平面速度平方误差最小的一帧，不缩放或拼接。若候选池为空，回退到全库均匀抽样。
   - 约 80% 的 RSI 保留均匀抽样。混合库的 PHP 占比约 0.8 × 70,942/78,342 ≈ 72.44%。按第 4 节平滑速度标签，各方向的预期占比为对应定向概率加上所选库中该方向起点占比的 80%。后退、左移、右移在混合库中约为 11.29%、5.52%、5.51%，在单库中约为 23.63%、10.35%、10.39%。单库的 7,400 个起点中分别有 1,261、495、499 个属于这三类。
3. 按物理 Rev10 URDF 做腿部正向运动学。每脚四个碰撞球，计算最低球底高度 h。仅将重置骨盆 z 上调 max(0, 0.002 − h) 米，再加环境地面原点高度，保留原有腾空。附加表按每个起点存放修正高度与 wxyz，混合库约 1.49 MiB，单库约 0.14 MiB。重置高度修正不参与关节速度和判别器特征计算。
4. 用随机偏航左乘参考四元数，再将骨盆局部线速度和角速度旋转到世界系。调用 `write_root_link_state_to_sim`，由 Isaac Lab 处理骨盆原点与质心的偏移。按已有的 G1 顺序写入 29 维关节位置和速度。保留原动作映射、终止时帧对过滤及 Actor/Critic 归一化。
5. `Train/AMP/reset_count`、`rsi_count`、`rsi_fraction` 分别记录本轮重置数、命中数和占比。无重置时占比记 0。同前缀下新增 `rsi_backward_count`、`rsi_side_left_count`、`rsi_side_right_count`，包括均匀抽样时命中对应标签的起点。跨多轮汇总时，各方向计数之和分别除以总 RSI 命中数。

### 判别器与策略更新

1. `act_with_obs_pack` 在每次环境动作之前保存未归一化的 AMP 状态和当步指令，涵盖第一步。Runner 只归一化 policy 和 critic，AMP 组独立于 368 维 policy 和 99 维 critic。
2. Isaac Lab 返回终止后可能已重置的状态。将前后两帧拼接，排除 done、timeout 及非有限对。这些步风格奖励为零，不进入 D 更新。下一步从已重置状态重新配对，不把前一回合的状态延续过来。指令覆盖不会影响风格项。
3. 每轮将有效原始帧对写入容量 100,000 的环形策略回放池。每次 PPO 小批量更新时从策略回放池和专家缓存分别有放回抽取同等数量的样本。首次获得可用策略对前，只更新 PPO。后续即使某一轮无有效对，仍可使用之前的有效样本。
4. 令 Dp、De 分别为归一化后策略与专家对的判别器分数。分类损失为 0.5 × [mean((Dp+1)²) + mean((De−1)²)]。按上游源码，梯度惩罚仅对**未归一化**专家对 x 计算 10 × mean(‖∇x D(x)‖²)。两项与 PPO 的裁剪策略损失、价值损失和负熵项共同反向传播。风格奖励在采样时停梯度，PPO 回报不直接反传至判别器。
5. 训练存档标记 `g1_tienkung_lsgan_v1`。保存策略、价值、判别器、在线统计、联合 Adam 状态、参考库统计及指令课程。联合优化器单独使用 `amp_optimizer_state_dict` 键，使普通 PPO 回放可跳过训练优化器。恢复时检查方法与动作库，重新预载专家对，策略回放池从空开始。原 368 维 BCE 存档可继续回放和评测，无法恢复联合训练。

## 6. AMP 独立行走奖励

[配置及权重](../../../source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_amp_env_cfg.py)位于 `G1OmniLocoAmpRewardsCfg`。[向量化函数](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_rewards.py)处理跟踪、静止姿态、关节功率和足部约束。两条路线各自维护奖励，旧 Flat 的 19 项配置未改。只有训练会加入判别器风格项。

### 参考实现与 G1 适配

依据 [TienKung-Lab 行走配置](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/legged_lab/envs/tienkung/walk_cfg.py#L63-L159)、[奖励源码](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/legged_lab/mdp/rewards.py)及[环境步进](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/legged_lab/envs/tienkung/tienkung_env.py#L420-L477)，保留 24 项非周期奖励的用途。排除 `gait_feet_frc_perio`、`gait_feet_spd_perio` 和 `gait_feet_frc_support_perio`。没有固定步频、步态相位观测或周期掩码。第 25 项继续复用 G1 的 [foot_clearance_reward](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/rewards.py)。训练与 Play 使用同一套任务奖励。指令切换仍在当前动作计分之后，避免用下一条指令评价上一条动作。

**足间距。** 对 17 条 WalkandRun 在各片段内形成的 7,400 对相邻帧，取首帧，将左踝减右踝的位置向量旋转到骨盆完整局部坐标系。纵向、横向和偏航速度采用第 4 节的片内平滑估计。按帧对等权统计，不能视作训练时的指令标签或接触标签。

| 子集 | 样本 | 有符号横向踝距中位数 | 统计条件 |
| --- | ---: | ---: | --- |
| 全部 | 7,400 | 0.218 m | 片内首帧 |
| 稳定前行 | 679 | 0.178 m | 持续分层 ≥0.4 s，0.5 < vx < 1.5，横速绝对值 <0.1，偏航速率绝对值 <0.35 |
| 近静止 | 1,332 | 0.244 m | 持续分层 ≥0.4 s，平移速率加偏航速率绝对值 <0.1 |

G1 Rev10 默认站姿横向踝距约 0.237 m。天工的 0.299 m 目标比这三组中位数都宽。改用 0.15～0.25 m 免罚区间，覆盖 640/679 个稳定前行样本。侧移或明显转向时解除横向限制。三维踝距的 1% 分位为 0.164 m，最小间距阈值从 0.20 调为 0.16 m，全部样本中触发占比从 6.97% 降至 0.82%。该项始终生效。

**静止腿姿。** 近静止样本两膝合并中位数为 0.152 rad。为保留屈膝余量，静止腿姿目标取 [Rev10 默认值](../../../source/instinctlab/instinctlab/assets/unitree_g1.py#L576)的 0.42 倍，髋俯仰、膝、踝俯仰依次约 −0.131、0.281、−0.152 rad。左右足俯仰接近水平。按 URDF 正向运动学估算，双足最低碰撞球距地 2 mm 时，骨盆高度由默认姿态的 0.759 m 变为 0.788 m。这里只调静止奖励，保留初始姿态、RSI 与关节目标零点。行走和原地转向不受静止姿态约束，不能据此认定行走屈膝会改善。

**姿态与动作。** G1 有三自由度腰部，躯干和骨盆分别约束。静止时将 29 个关节分为 7、14、8 三组，各计一次。上肢纳入腕部后降低单关节权重。G1 的动作缩放为 1.0，天工为 0.25。髋部权重按 G1 初始噪声和全向任务选取。若动作独立、均值为零、标准差为 0.30，四个髋滚转和偏航输出的预期合计惩罚幅度从约 0.957 降至 0.239，给侧向平衡和转向留出空间。该估算只用于选择初值。

**踝部负载。** G1 四个踝执行器仿真力矩限值均为 50 N·m，权重取 −1/(4×50²)。四轴都达到限值时，该项的积分前惩罚为 −1，天工原系数在同样输入下为 −5。隐式执行器提供估计力矩。Rev10 URDF 标称总质量约 33.34 kg，保留 500 N 的双足竖直力向量范数阈值，约为标称重力的 1.53 倍。质量随机化会改变该比例，实际冲击和饱和率待测。

### 公式和权重

设 c = ‖水平速度指令‖₂ + 偏航指令绝对值。下面为控制周期积分前的权重。关节动作幅度取原始策略输出绝对值，单轴计分上限 100，不改变实际动作。踝部均按左、右 `ankle_roll_link` 分别解析传感器和刚体索引。历史接触取最近 3 个 5 ms 物理采样。

| 项 | 天工 | G1 | G1 计算 |
| --- | ---: | ---: | --- |
| track_lin_vel_xy_exp | +1 | +1 | 根刚体质心世界线速度按骨盆航向变换，exp(−水平跟踪误差平方和 / 0.5²) |
| track_ang_vel_z_exp | +1 | +1 | exp(−世界系根偏航速率跟踪误差平方 / 0.5²) |
| lin_vel_z_l2 | −1 | −1 | 根局部 z 线速度平方 |
| ang_vel_xy_l2 | −0.05 | −0.05 | 根局部 xy 角速度平方和 |
| energy | −0.001 | −0.001 | 29 轴力矩与角速度逐项乘积的 L2 范数 |
| dof_acc_l2 | −2.5×10⁻⁷ | −2.5×10⁻⁷ | 关节加速度平方和 |
| action_rate_l2 | −0.01 | −0.01 | 当前与上一步原始动作差的平方和，局部重置后首个动作计零 |
| undesired_contacts | −1 | −1 | 历史净接触力模长超过 1 N 的骨盆、躯干、膝、肩 roll、肘和腕刚体数量 |
| body_orientation_l2 | −2 | −2 | 躯干局部单位重力 xy 投影平方和 |
| flat_orientation_l2 | −1 | −1 | 骨盆局部单位重力 xy 投影平方和 |
| termination_penalty | −200 | −200 | 非超时终止，同一步同时超时也不罚 |
| feet_slide | −0.25 | −0.25 | 历史净接触力模长超过 1 N 的踝刚体质心水平速率之和，静止也计算 |
| feet_force | −0.003 | −0.003 | 双踝竖直净接触力向量的 L2 范数减 500 N 后裁到 [0,400] N |
| feet_too_near | −2 | −2 | max(0, 0.16 m − 两踝原点三维距离) |
| feet_stumble | −2 | −2 | 任一踝当前水平净力模长 > 5 倍竖直分量绝对值，每步最多计一次 |
| dof_pos_limits | −2 | −2 | 全关节软限位越界距离之和，G1 软限位因子 0.9 |
| joint_deviation_hip | −0.15 | −0.15 | c < 0.1 时，双髋 roll、yaw 和腰三轴相对默认值的绝对偏差和 |
| joint_deviation_arms | −0.20 | −0.10 | c < 0.1 时，双肩、肘、腕相对默认值的绝对偏差和 |
| joint_deviation_legs | −0.02 | −0.05 | c < 0.1 时，双髋 pitch、膝、踝相对 0.42 倍默认值的绝对偏差和 |
| ankle_torque | −0.0005 | −0.0001 | 四踝轴估计力矩平方和 |
| ankle_action | −0.001 | −0.001 | 四踝轴动作幅度和 |
| hip_roll_action | −1 | −0.30 | 双髋 roll 动作幅度和 |
| hip_yaw_action | −1 | −0.20 | 双髋 yaw 动作幅度和 |
| feet_y_distance | −2 | −2 | 指令横速绝对值 <0.1 m/s 且偏航速率绝对值 <0.35 rad/s 时，有符号横向踝距到 [0.15,0.25] m 区间的距离 |
| foot_clearance_reward | 无 | +0.5 | 单支撑且满足下述条件时，exp(−((h−0.08)/0.05)²) × tanh(2u) |

摆脚奖励使用完整指令向量 (vx, vy, wz) 的二范数 > 0.1，包含原地转向。要求恰有一脚 `current_contact_time > 0`，另一脚未接触且 `current_air_time > 0`。h 为摆动踝减支撑踝的世界高度差，单位 m。u 为两脚世界系水平速度差的二范数，单位 m/s。双脚腾空、双脚支撑或双脚相对水平速度为零时该项都为零。它不会惩罚腾空，也不能保证左右交替。单脚支撑时反复摆动另一只脚仍有可能得分。

```text
r_task = 0.02 × Σ(w × f)
r_style = max(0, 1 − 0.25 × (D(normalized_pair) − 1)²)
r_total = 0.7 × r_task + (1 − 0.7) × 0.3 × valid × r_style
```

[行走配置](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/legged_lab/envs/tienkung/walk_cfg.py#L333)与[混合公式](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/rsl_rl/rsl_rl/modules/discriminator.py#L124)对应上述默认值。有效帧对 D=0 时贡献 0.0675，D=1 时达到上限 0.09。任务奖励在环境中积分一次，风格项不再乘 dt。正向任务项合计每步上限从 0.05 缩放到 0.035，终止惩罚由 −4 缩放到 −2.8。超时价值补偿在混合后单独添加。配置风格系数为 0 时保持完整任务奖励，跳过动作库、RSI 和判别器。

保留 20 s 超时和躯干、肩、肘、腕、髋、膝指定刚体非法接触终止，接触阈值 1 N。保留材质、躯干质量、初态随机化和每 10–15 s 水平速度推扰。新版本的训练目录带 `G1OmniLocoAMP_TK24_Front_CmdV4_Clearance_RSI`，默认运行名为 `amp_obs368_scale1_php100_walk17_lsgan`（混合库）或 `amp_obs368_scale1_walk17_lsgan`（单库）。从 CmdV3 续训时记录切换轮次，对照实验应保持起始权重一致。

## 7. 测试、回归与验证边界

本轮重跑了仓库检查、两种动作库审计、全部 CPU 测试和两种数据源各 20 轮模拟环境更新。用真实混合库、CPU 替代场景和种子 42 做 100,000 次重置，50,127 次命中 RSI，按动作标签计后退 5,675 次（11.32%）、左移 2,709 次（5.40%）、右移 2,755 次（5.50%）。换为 WalkandRun 单库，种子和命中数相同，后退 11,616 次（23.17%）、左移 5,136 次（10.25%）、右移 5,285 次（10.54%）。两种配置下新指令要求定向匹配的 9,976 次均在写回后验证了对应方向的瞬时主速度分量。以下奖励对照、Clip 02 等保留此前验证记录。

- 执行 `python -B -m scripts.tools.compare_tienkung_rewards <可信的 TienKung-Lab 目录>`，读取上游 `e09a70b` 的行走配置和奖励源码。256 组固定种子的合成输入中，24 项里 17 项原始计算相符，最大绝对差约 5.07×10⁻⁷。其余 7 项调整了输入、阈值或公式。共 5 项更改权重，其中 2 项同时更改输入。脚本使用替代的 Isaac Lab 通用函数和配置接口，不比较已移除的 3 项周期奖励或 G1 独有抬脚项。
- 另用本机 Isaac Lab 2.3.2 的 `configclass`、`SceneEntityCfg`、通用奖励与 `RewardManager` 配合替代场景，加载全部 7,417 帧 WalkandRun 的刚体及关节位姿、速度。25 项均能解析和计算，批量结果有限。接触、力矩、默认角、控制动作和终止等为合成输入，验证范围仅限计算与接口。

| 实际执行 | 结果 |
| --- | --- |
| Windows `pattern`，Python 3.10.11，PyTorch 2.12.0+cpu | 154 项通过。验证单库无需 PHP，单库的判别器帧对、RSI 姿态和状态张量与混合库中对应的 17 条逐元素一致。训练拒绝所选库不完整、多路径、伪装格式、跨库续训和旧版 BCE 续训。用替代 AppLauncher 检查训练脚本解析，默认、两种显式选项、错误名称和误用于 Baseline 均符合预期。 |
| 定向 RSI | 覆盖随机偏航、局部重置、方向计数、缺失方向回退、普通指令的均匀抽样与专家预载不变、续训保持首条指令。40,000 次重置的分布回归验证三个方向各自与预期的差值小于 1 个百分点。 |
| RSI | 验证全部 78,342 个起点关节角及角速度在 Rev10 限位内，核对 70,942 对 PHP 关节角和重新差分的速度。用 WalkandRun 记录的踝姿态独立复算其 7,400 个重置高度，误差小于 3 微米。WalkandRun 帧对与原单库逐元素相等。单测覆盖局部重置、0/0.5/1 概率、无效值、双速度旋转和计数。另载入本机 Isaac Lab 2.3.2 的真实四元数函数与替代场景，7,400 次姿态投影回 67 维特征的最大绝对误差小于 2.39 × 10⁻⁶。种子 42 的 4,096 次抽样中有 2,051 次命中。使用本机 configclass 和替代场景依赖核对了训练与 Play 默认值、字典覆盖和实例隔离。 |
| 摆脚奖励（前版记录） | 新增 2 项单测，覆盖左右脚互换、传感器索引、相对高度与速度、纯转向、静止、双支撑、双脚腾空和计时未初始化。隔离加载 15 项奖励配置，使用 17 条 WalkandRun 的 7,417 帧位姿与速度验证摆脚项。以两踝高度差超过 2 cm 时较低脚支撑构造模拟计时，前进指令 0.8 m/s 时与独立公式最大差为 0。零指令和全腾空时均为零。NPZ 未提供真实足力，本机缺少 Isaac Sim，尚未实测仿真接触或步态。 |
| 无效 AMP 路径隔离 | 临时指定不存在的数据目录，再跑注册检查与旧 84 项，全部通过。验证旧测试进程未导入 `instinct_rl.amp_motion`。 |
| `scripts/check_repo.py` | 解析 288 份 Python 文件，34 个 Gym 注册，原五阶段 12 个和新增 AMP 2 个训练及 Play ID 齐全。两份 Rev10 URDF 各 35 个网格，5 份动作选择及 11 份 Baseline NPZ 完整。117 条 AMP 文件由独立清单测试验证。 |
| Clip 02 回归 | 363 帧、60 Hz，启动 0.726 s，入口 −0.987830 m，出口 +1.226418 m，与基线相符。 |
| 配置与接口 | 本地 Isaac Lab 2.3.2 的 configclass、字典和配置解析代码配合替代的缺失环境依赖做隔离验证。验证 PPO、AMP、Play 的有效算法配置、YAML 往返和嵌套配置隔离。云端真实 Gym 和场景仍待验证。 |
| 躯干前向扫描 | 使用本机 Isaac Lab 2.3.2 的真实配置类和网格函数，Gym 与场景依赖用替代接口。原 PPO 先载入和 AMP 先载入均通过。AMP 训练、Play 的 272 个局部坐标与原网格每行后 16 点最大绝对差约 2.24 × 10⁻⁸ m。验证了错误偏移、反序及错误点数会触发异常。 |
| 独立环境与奖励 | 前版先载入 AMP 训练与 Play，未导入旧环境或旧 OmniLoco Runner。使用 Isaac Lab 2.3.2 配置类与替代场景实例化后，对比原任务命令、动作、观测与终止。以 455 帧真实行走数据、模拟接触力、零力矩及合成动作和终止标志运行 14 项奖励，均返回形状 [455] 的有限值。7 项新增单测覆盖方向、姿态门控、功率、滑移、足距、载荷和注册。 |
| 参考和机器人特征 | 用 17 条 WalkandRun 原始动作的刚体姿态和关节速度独立复算全部 7,400 对 140 维特征，与离线重排、差分和正向运动学结果一致。补测片内插值、极短片段、等概率抽片及分块预载。 |
| 算法边界 | 验证有效与无效帧、超时补偿顺序、指令无门控、回放池绕回、风格只混合一次、零系数、旧格式与数据不匹配拒绝。PPO 单独反传不给 D 产生梯度。 |
| 指令课程 | 本地 Isaac Lab 2.3.2 真实命令基类配合替代场景，验证初、中、末和超出计划时限，分别为 [5,10]、[3.5,7.5]、[2,5]、[2,5] 秒。显式跨越定时边界，检查同一步局部重置、定时换令、首次采样、统计清零及恢复时限。原生 Runner 存档与读档测试覆盖周期标签与实际步数不一致、480 步接续到 528 步、旧版警告和零风格。 |
| 真实参考 + 合成向量环境 | 32 个并行输入，每轮 24 步，共 20 轮，每轮 20 次联合更新。测试夹具将两类缓存缩至各 1024 对，使用真实 RSI 采样和模拟写入接口，观测及转移为合成数据。D 和 Actor 参数均变化，梯度、损失、统计有限。混合库末轮 MSE 0.017305，加权梯度惩罚 0.047431，联合损失 −0.022982。单库末轮 MSE 0.018189，加权梯度惩罚 0.049347，联合损失 −0.019621。这些数值只验证更新链路。两种配置均验证保存、同库续训、Play 和教师加载。 |
| 存档与加载 | 368 维 AMP 权重恢复后继续更新。AMP Play 与 `TeacherAdapter` 的归一化和 29 维动作均值一致。评测脚本分别验证 368 维和 623 维教师，并确认两个版本的权重交叉加载均被拒绝。原 Stage 2 未运行。 |
| 评测逻辑 | 14 组 × 2 副本 × 400 步合成轨迹通过，检查种子、摔倒与超时、滑移、动作变化、停车再走、转向角环绕、恢复及三类支撑筛选。 |

### 前版 AMP 算法与 TienKung-Lab 源码的数值对照

使用可信的本地 TienKung-Lab 仓库（提交 `e09a70b`），从本仓库根目录执行 `python -B -m scripts.tools.compare_tienkung_amp <TienKung-Lab目录>`。脚本直接加载上游判别器、归一化器和 AMPPPO.update。固定 CPU 随机种子 123，使用同一套 G1 网络权重、128 个样本、相同初始统计与 PPO 批次。采样器和仿真接口由固定输入替代，使用默认 20 万专家和 10 万策略缓存容量。

| 指标 | 上游实现 | G1 实现 | 最大绝对差 |
| --- | ---: | ---: | ---: |
| 判别器分类损失 | 1.01065922 | 1.01065922 | 0 |
| 加权梯度惩罚 | 0.0163034089 | 0.0163034089 | 0 |
| 价值损失 | 0.028012434 | 0.028012434 | 0 |
| 熵 | 6.2340045 | 6.2340045 | 0 |
| 判别器输出、单步混合奖励 | 同一批 | 同一批 | 0 |
| 判别器与策略梯度、一次 Adam 更新后参数 | 同一批 | 同一批 | 0 |
| 更新后的在线均值、方差 | NumPy | PyTorch | 5.22×10⁻⁸、1.94×10⁻⁷ |

差异来自在线统计的浮点归并顺序。此次比较只覆盖固定输入的数值计算。G1 使用 29 关节、掌心和踝部坐标，保留 G1 的策略与价值网络、任务奖励、指令课程、RSI 及终止帧过滤。原始机器人、动作分布和仿真环境不同，不能据此推断训练后的步态表现。

复现两种数据源各自的 20 轮 CPU 验证可在 Windows PowerShell 中运行以下代码。环境变量仅在子进程中生效。实际单测使用临时权重并在退出后销毁，不形成可部署模型。

```powershell
$py = (Get-Command python).Source
& $py -B -c "import os, unittest; os.environ['AMP_MOTION_DIR']='data/amp_locomotion'; os.environ['AMP_CPU_SMOKE_ITERS']='20'; unittest.main(module=None, argv=['unittest','discover','-s','scripts/tests'])"
```

本地识别到 AMD Radeon Graphics，无 `nvidia-smi`，WSL 未装 Linux 发行版。`python -B -m scripts.check_install` 在 `Missing required package: isaacsim` 停止。已有 Python 进程未匹配训练脚本或 Isaac。本次没有连接云端，没有安装模拟器、驱动或改动用户环境。尚未执行真实 Isaac Lab 训练、真机/仿真步态评价、GPU 显存与吞吐测量、旧 PPO 仿真短回归。现有本地权重与导出包不能替代已核验的 OmniLoco 对照。

## 8. 训练、续训、回放与评测

[操作指南](stage1a_amp.md)包含数据准备、配置检查、32 环境 20 轮冒烟、读档追加 2 轮、隔离目录旧任务短回归及后续 Stage 2 接口。指定实际空闲卡。续训时核对 `params/agent.yaml` 中的 `algorithm.amp_dataset` 和 `params/env.yaml` 中的奖励，重复传入相同的 `--amp_dataset`。新版断点校验数据源和动作统计，旧版没有来源字段的 LSGAN 断点仍检查动作统计。切换数据源应从头训练。同库同奖励的 CmdV3 可直接续训，首轮即使用 CmdV4 的指令和定向 RSI。

```bash
# 在仓库根目录执行
conda activate isaaclab
MOTIONS="$PWD/data/amp_locomotion"
DATASET=walkandrun  # 混合库使用 mixed
TRAIN=Instinct-Unified-OmniLoco-AMP-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-G1-Play-v0
GPU=0
AMP_MOTION_DIR="$MOTIONS" python scripts/tools/audit_amp_motions.py --amp_dataset "$DATASET"

# 正式训练
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --amp_dataset "$DATASET" --headless --num_envs 4096 --max_iterations 20500 --seed 42

# 用实际运行目录替换占位符。下列命令按需分别执行。
RUN="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp/<正式运行目录名>"
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --amp_dataset "$DATASET" --headless --num_envs 4096 --resume --max_iterations 1000 \
  --load_run "${RUN}$" --checkpoint 'model_20500\.pt$'

CUDA_VISIBLE_DEVICES="$GPU" bash play.sh --task "$PLAY" --num_envs 4 \
  --load_run "${RUN}$" --checkpoint 'model_20500\.pt$'

OUT="$PWD/logs/amp_eval/$(date +%Y%m%d_%H%M%S)"
CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}" \
  python scripts/instinct_rl/eval_amp_loco.py --headless --task "$PLAY" \
  --checkpoint "$RUN/model_20500.pt" --seed 42 --replicas 32 \
  --output "$OUT/amp.json" --states "$OUT/amp_walk.npz"
```

`model_20500.pt` 仅代表预算终点。没有根据实测推荐任何轮次。原行走教师启动命令仍为 `bash train.sh --task Instinct-Unified-OmniLoco-G1-v0 --headless --num_envs 4096 --max_iterations 20500`。不要与新任务争用同一张卡。

## 9. 实验判断与后续建议

1. **先做云端验收。** 检查 `Step/AMP/valid_fraction`、`task_weighted`、`style_weighted`、`mixed_reward`、`Train/amp_updates` 和 `Train/AMP/replay_size`。`Loss/discriminator_gradient_penalty` 是未乘 10 的梯度项，`Loss/amp_total_loss` 已包括加权梯度项，`Loss/total_loss` 是完整联合损失。确认显存余量和训练吞吐后再安排正式训练。
2. **用相同的评测协议选择权重。** 14 组各 8 s，3 s 和 5 s 切指令，受推组在 3 s 施加随机水平 0.5 m/s 速度增量。比较初始状态摘要和推扰向量，再看各指令速度 RMSE、摔倒、超时、非有限值、踝部滑移代理、动作差 RMS、停车距离、转向误差和恢复率。评测以竖直力 >10 N 判接触，训练滑移项以最近 3 次净力模长最大值 >1 N 判接触，二者均使用踝质心水平速率。抬脚奖励使用传感器计时状态。新旧路线的奖励公式不同，报告以 `task_reward` 标记当前评测配置及权重，不能用 `task_return` 比较新旧策略。终止后不把重置状态计作成功样本。
3. **检查数据覆盖与判别器过拟合。** 原地左转没有持续样本。取消指令门控后，应单独记录侧移和两个方向的原地转向误差。若策略分数长期低于 −1，风格贡献会降到 0。结合回报、支撑时序和跟踪误差判断。 定向池全部来自 WalkandRun，后退涉及 4 条片段，左右各仅 1 条。参考速度可能超过 0.5 m/s。分别核对低速和 0.5 m/s 下的横向、后退误差与重置后早期摔倒率，并复查前进和斜向前进有无退化。
4. **支撑采样只作候选。** 仅收集前进组 1 s 后、全程存活、水平与偏航误差各 ≤0.2、重力 z <−0.95 且有支撑的时刻。核对左、右、双支撑数量和接触稳定性后再用于后续研究。当前没有实施 Climb58 解耦、过渡、地形扩展、视觉蒸馏或实机部署。
5. **对照半蹲跳跃。** 观察 `Episode_Reward/foot_clearance_reward/sum`，同时查看评测 `cases.forward.steady` 的单支撑占比、水平速度误差和足滑。有效步中的双脚腾空占比可由 1 减单支撑和双支撑占比得到。对比左右脚是否实际轮换，排查单脚悬摆。相同种子和并行数下使用 `env.rewards.foot_clearance_reward.weight=0.0` 可关闭新增项。
6. **观察适配参数。** 先核对站立、停车、原地转向和侧移，特别关注脚步过宽、踝力矩饱和、落地冲击和髋部摆动。如需消融，分别改变静止腿姿比例和横向踝距惩罚，命令见指南。
7. **判断持续屈膝是否改善。** 对相同速度指令下的 Play 导出 `--states`，比较单支撑时支撑侧膝角分布、双膝同时明显弯曲的比例及骨盆高度，结合速度误差和存活率解释。采集过滤会排除失败轨迹。按指南分别减半风格贡献或关闭 RSI，以区分两项改动的影响。
