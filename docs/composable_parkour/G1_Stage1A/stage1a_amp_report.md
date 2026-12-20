# Composable Parkour · Stage 1A 开发报告

2026-12-20 · Windows 工作区 · [操作指南与完整命令](stage1a_amp.md)

**当前状态**　用户观察到加入摆脚净空奖励后已有步态，仍持续屈膝。本版在 `ff98a95` 上为 AMP 训练加入 50% 参考状态初始化（RSI），将单步风格系数由 0.002 提高到 0.003。保留原来的 15 项任务奖励、关节默认偏置、网络、WalkandRun 和指令课程。已完成 CPU 检查，尚未做 Isaac Sim 物理仿真。能否改善蹲姿仍待实测。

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
| 旧版使用 PHP 与 WalkandRun 合并库 | 按用户最新要求，只用 17 条 WalkandRun 生成专家对、计算归一化统计和采样。PHP 保留在归档中，供离线回放与复核。 |
| Preflight 要求保留 14 项奖励 | 按用户 12 月 20 日的要求，AMP 训练和回放新增第 15 项摆脚净空奖励。复用共享行走函数，独立配置参数。没有改动 Flat、OmniLoco 或其他阶段。 |
| v3 建议初始风格系数 0.002，前版全部采用默认姿态随机重置 | 按用户最新要求引入 RSI 并提高风格权重。50% 和 0.003 为本轮工程初值，保留一半常规重置，风格项在相同 logit 和覆盖权重下增大 50%。按本次明确指令提交并推送本轮修改。 |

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
| 新增 | [RSI 重置](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_rsi.py) 和 [RSI 测试](../../../scripts/tests/test_amp_rsi.py)。本次同时更新环境与 Runner 配置、特征常量、动作库、派生算法、双路线配置验收、算法测试、指南和本报告。 |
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

AMP 自己定义场景、动作、指令、Actor/Critic 和判别器观测、奖励、重置、推扰、终止与监控。训练配置直接派生自 Isaac Lab 的 `ManagerBasedRLEnvCfg`，Play 只复用新的 AMP 环境，运行类直接派生自项目的 `InstinctRlEnv`。两者都不依赖 `flat_env_cfg.py`、`omni_loco_env_cfg.py` 或旧 OmniLoco Runner。新 Runner 复用公共网络和 PPO 超参数。共享底层 G1 Rev10 资产、执行器、归一化、PPO、`OnPolicyRunner` 和训练脚本。旧环境与 Stage 2–5 训练配置没有改动。AMP Play 关闭观测噪声及随机推扰，定量对照时也对旧 Play 应用这两个设置。

仿真周期 0.005 s，decimation 4，控制周期 0.02 s，回合 20 s。15% 站立。纵向速度 [−0.5, 1.5] m/s，横向 [−0.5, 0.5] m/s，偏航 [−1.5, 1.5] rad/s。禁用 heading 指令。动作按独立的 `G1_JOINT_ORDER` 排列，与 `OMNI_LOCO_JOINT_ORDER` 逐项对齐，关节目标为默认姿态加 1.0 倍动作，不在关节动作项另做裁剪。保留关节顺序、正负动作探针、指令、控制周期和执行器检查。运行时另校验 AMP 的挂点、航向对齐、射线数及每条射线的局部坐标。

### CmdV3 指令课程

每次重置或到期只抽一个类别。机体系指令在采样时直接写入，覆盖父类独立的站立采样。原 PPO 继续使用前向上限 1.0 m/s、固定 10 s 和 15% 站立。

| 类别 | 概率 | 组内生成规则 | CPU 种子 42 抽取 100,000 次 |
| --- | ---: | --- | ---: |
| 站立 | 15% | 三轴全零 | 15,039 |
| 纯前进 | 30% | 一半等概率选 0.5、0.8、1.0 m/s，一半在 0.11～1.5 m/s 均匀采样。横移和偏航为零 | 29,963 |
| 原地转向 | 15% | 线速度全零，左右等概率，偏航幅度 0.35～1.5 rad/s | 14,834 |
| 低速微调 | 15% | vx ∈ [−0.3, 0.5]、vy ∈ [−0.3, 0.3]、偏航 ∈ [−0.5, 0.5] | 15,233 |
| 全向混合 | 25% | 按全范围独立均匀取各分量 | 24,931 |

上述组内连续分布和常用点占比为实现选择。低速和混合中，若平移速率 <0.1 且偏航幅度 <0.35，则沿 vx 原方向额外偏移 0.11 m/s，零值取正向，避免落入 AMP 静止分层。没有对非零转向做线速度清零。实测真正发送的五类计数与表中一致，前向超过 1.0 m/s 的有 11,575 条。三个常用纯前进点依次为 4,996、5,138、4,924 条。这些是采样器统计，不能代表跟踪效果。

令 p = min(累计控制步数 / 492000, 1)，每次抽取的新时限均匀分布于 [5−3p, 10−5p] 秒，已发出的指令保留至重置或到期。分母为 20,500 × 24，可通过 `env.commands.base_velocity.curriculum_steps` 配置，不乘并行环境数，不随短跑长度变化。实际存盘字段 `command_curriculum` 含控制步数、计划步数和初末时限。加载后按恢复进度重抽新场景的首批时限，配置不匹配时报错。旧版 368 维试跑没有课程状态，加载时明确警告并用存档迭代号乘每轮步数估算切换点。此类分段实验应单列。

`Train/Commands/` 下 `reset/*`、`timed/*` 分别记录两种来源的五类计数，在动作首次使用时记一次，防止初始化多次 reset 重复统计。`sent/*` 按每个控制步的未归一化真实指令统计三轴均值、极值、常用点、高速及各组占比。微调与混合取值有交集，保留抽样标签区分。这套统计和存档在风格系数为零时也生效。原架构的命令覆盖和跟踪监控在 AMP 下使用完整速度范围。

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
| Discriminator | 连续两帧，每帧骨盆原点局部线速度 3、局部角速度 3、局部单位重力 3、绝对关节角 29、关节速度 29，共 134 | 256 → 128，ELU | 1 个未经 sigmoid 的 logit |

Actor 和 Critic 使用各自的 `EmpiricalNormalization`。只有 Actor 读取带噪策略观测。AMP 的独立组为 `state(67) + command(3)`。后 3 维用于数据覆盖权重和指令日志。判别器没有命令、高程、上一步动作、世界位置和环境编号。与原 Critic 的相对关节角、根质心速度区分开，直接读取 `root_link_lin_vel_b` 和 `root_link_ang_vel_b`，与专家骨盆原点对齐。部署和 Stage 2 监督不需要判别器、参考动作或额外网络。

- PPO 保留 24 步、每轮 5 个 epoch、每个 epoch 4 个 minibatch。AdamW 初始学习率 0.001，adaptive，目标 KL 0.01，裁剪 0.2，裁剪价值损失，价值系数 1，熵系数 0.008，γ=0.99，GAE λ=0.95，最大梯度范数 1。
- 判别器使用 AdamW，学习率 0.0001，weight decay 0.0001。每轮最多 4 次更新，每次至多各 4096 个策略对和参考对，按有效索引有放回采样。单进程单卡，限制梯度惩罚的峰值批量。4096×24 个状态对的双缓冲约 100.5 MiB，WalkandRun 专家对约 3.8 MiB，均按 float32 估算，不包含仿真、PPO 和中间激活。
- 归一化统计来自训练启动时全库相邻帧对中的两帧。两类样本和两个时间点共用 67 维均值与总体标准差。线速度、角速度、重力、关节角、关节速度的标准差下限分别为 0.2、0.5、0.1、0.15、1.0。标准化后裁至 [−5, 5]。统计随 D 的缓冲区保存，训练中固定。

## 4. 专家数据和覆盖

当前训练目录为 `data/amp_locomotion/WalkandRun`。旧命令指定父目录时，训练入口会定位到该子目录。启动阶段检查目录、每条动作格式和刚体顺序，训练拒绝 PHP 及多路径覆盖。离线工具允许显式查看归档。之前核验过的合并库保留不动。

### 切换数据的依据与局限

按文件中全部帧等权，PHP 与 WalkandRun 的骨盆世界高度均值分别为 0.7438 m 和 0.7617 m。实际训练采用分层采样。下表按采样累积分布相邻值之差加权，每对取两端的平均骨盆高度和双膝关节角。水平速度使用下述航向平滑估计。

| 专家池 | PHP 抽样占比 | 骨盆高度 | 双膝平均角 | 平均水平速率 |
| --- | ---: | ---: | ---: | ---: |
| 旧混合库 | 63.65% | 0.7597 m | 32.56° | 0.669 m/s |
| 当前 WalkandRun | 0% | 0.7631 m | 27.30° | 0.662 m/s |

更换数据后，专家样本的预期膝角减少 5.26°，骨盆高度增加约 3.4 mm。判别器可见绝对关节角和速度，输入不含骨盆世界高度。上述数据支持检验屈膝风格的变化，无法单独确认半蹲跳跃的原因。对照时保留同样的种子、并行数和指令，重点观察 0.5、0.8、1.0 m/s 前进时左右脚是否交替支撑，以及双脚同时腾空的比例。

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

| WalkandRun 分层 | 总对数 | 持续对数 | 采样占比 | 基础权重 |
| --- | ---: | ---: | ---: | ---: |
| 静止 | 1620 | 1597 | 15.71% | 1 |
| 慢进 | 312 | 312 | 10.48% | 1 |
| 前进 | 910 | 825 | 15.71% | 1 |
| 后退 | 1261 | 1256 | 10.48% | 1 |
| 左移 | 495 | 492 | 8.38% | 1 |
| 右移 | 499 | 486 | 8.38% | 1 |
| 原地左转 | 0 | 0 | 0% | 0 |
| 原地右转 | 216 | 216 | 3.62% | 0.864 |
| 行进左转 | 665 | 594 | 10.48% | 1 |
| 行进右转 | 355 | 261 | 10.48% | 1 |
| 跑步代理 | 1067 | 1067 | 6.29% | 1 |

WalkandRun 速度直方图按左闭右开计数。给定分界点，首尾区间分别延至负无穷和正无穷。横速统计包含转弯，不能据此推断独立侧移覆盖。

| 量 | 分界点 | 从低到高的对数 |
| --- | --- | --- |
| vx，m/s | −0.5, −0.1, 0.1, 0.5, 1, 1.5 | 1252, 616, 2588, 326, 881, 872, 865 |
| vy，m/s | −0.5, −0.15, 0.15, 0.5 | 376, 530, 5849, 157, 488 |
| 偏航，rad/s | −1.5, −0.35, 0.35, 1.5 | 36, 849, 5556, 959, 0 |
| 平面速率，m/s | 0.1, 0.5, 1, 1.5, 2 | 1753, 868, 2720, 992, 916, 151 |

基础权重取持续对数除以 250，最高为 1。分层初始份额依表序为 15、10、15、10、8、8、4、4、10、10、6%，乘各层权重后重新归一。后退、独立侧移和原地转向只采持续段，其他层保留启停样本。预计算累积分布，在训练设备上批量抽样。

按当前执行指令查同一分层。若 vx < −0.1，额外取后退权重的较小值。若 |vy| > 0.15 且 |vy| > 0.5|vx|，另取对应侧移权重的较小值。这两种情况与转向同时出现时再乘 0.25。缺失区间的速度跟踪保持不变。该门控是首版启发式，5 秒饱和阈值没有经过实机调参。

## 5. AMP 数据流与损失

### 训练时的参考状态初始化

1. 训练算法加载 17 条 WalkandRun，并把同一个动作库交给 AMP 环境。向量包装器探测接口时尚未挂接动作库，Runner 在首次决策前重新重置所有环境，此时 RSI 已生效。Play、评测、原五阶段和风格系数为零的 PPO 对照都不使用 RSI。
2. 每个重置环境独立按 `env.rsi_probability` 抽取，默认 0.5，支持 0 到 1。命中时在 7,400 个有效帧对的第一帧中等概率采样，动作片段末帧不单独作起点。该抽样与指令及判别器的分层采样独立。仅覆盖本次命中的环境，保留原随机水平坐标和偏航扰动。不会在定时换令时重置机器人。
3. 按物理 Rev10 URDF 做腿部正向运动学。每脚四个碰撞球，计算最低球底高度 h。仅将重置骨盆 z 上调 max(0, 0.002 − h) 米，再加环境地面原点高度，保留原有腾空。形状为 7,400 × 5 的附加表存放修正高度与 wxyz，约 145 KiB。判别器所用速度仍由原轨迹求导。
4. 用随机偏航左乘参考四元数，再将骨盆局部线速度和角速度旋转到世界系。调用 `write_root_link_state_to_sim`，由 Isaac Lab 处理骨盆原点与质心的偏移。按已有的 G1 顺序写入 29 维关节位置和速度。保留原动作映射、终止时帧对过滤及归一化统计。
5. `Train/AMP/reset_count`、`rsi_count`、`rsi_fraction` 分别记录本轮实际重置数、命中数和占比。无重置时占比记 0。跨多轮汇总时用总命中数除以总重置数。速度指令和参考状态可能不匹配，应同时检查重置后的跟踪误差和早期跌倒率。

### 判别器与策略更新

1. `act_with_obs_pack` 在每次环境动作之前保存未归一化的 AMP 状态和当步指令，涵盖第一步。Runner 只归一化 policy 和 critic，AMP 组独立于 368 维 policy 和 99 维 critic。
2. Isaac Lab 返回终止后可能已重置的状态。将前后两帧拼接，排除 done、timeout 及非有限对。这些步风格奖励为零，不进入 D 更新。下一步从已重置状态重新配对，不把前一回合的状态延续过来。无覆盖的指令也不提供判别器负样本。
3. 复用 Wasabi 的 MLP、AdamW、AmpStorage、BCE、梯度惩罚和存档逻辑。原前馈采样器不按 done 筛选，派生算法在每轮选出有效下标。若整轮没有可用对，跳过判别器更新，照常更新 PPO。
4. 令 D 输出 logit。判别器使用策略标签 0、专家标签 1，两类 BCEWithLogitsLoss 均值等权平均，另加 10 倍输入梯度平方范数的均值。梯度惩罚覆盖两类样本。风格奖励用 `softplus(D)` 稳定实现 `−log(1−sigmoid(D))`，只在无梯度路径计算。PPO 更新后再独立更新 D。
5. 保存策略和价值网络、PPO 优化器、两组经验归一化、D 及其特征统计、D 优化器和迭代号。AMP 续训检查关键字段和参考库统计，恢复自适应学习率。统计相符不构成逐文件相同的证明，应保留原数据清单。新运行会重新初始化环境及未完成回合，不能据此声称逐步确定性复现。

## 6. AMP 独立行走奖励

[配置及权重](../../../source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_amp_env_cfg.py)位于 `G1OmniLocoAmpRewardsCfg`。[向量化函数](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/amp_rewards.py)处理跟踪、静止姿态、关节功率和足部约束。两条路线各自维护奖励，旧 Flat 的 19 项配置未改。AMP 训练与 Play 使用同一套 15 项任务奖励，只有训练会加入判别器风格项。

### 参考实现与 G1 适配

- 参考 [TienKung-Lab 行走配置](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/legged_lab/envs/tienkung/walk_cfg.py)和[奖励函数](https://github.com/Open-X-Humanoid/TienKung-Lab/blob/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0/legged_lab/mdp/rewards.py)中仅在近零指令约束默认姿态的思路，并引入功率、足部负载和最小间距约束。未设置固定步态时钟或固定步宽。
- 摆脚项复用仓库的 [foot_clearance_reward](../../../source/instinctlab/instinctlab/tasks/locomotion/mdp/rewards.py)。初值沿用 G1 已有参数。目标为摆动踝相对支撑踝的逐帧高度差，脚掌俯仰会改变实际足底净空。机器人和接触传感器分别按左、右 `ankle_roll_link` 顺序解析索引。传感器每 5 ms 更新一次，奖励每 20 ms 计算一次。
- 参考 [AMP_mjlab 的 AMP 任务配置](https://github.com/ccrpRepo/AMP_mjlab/blob/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/tasks/amp_loco/amp_env_cfg.py)、[G1 配置](https://github.com/ccrpRepo/AMP_mjlab/blob/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/tasks/amp_loco/config/g1/env_cfgs.py)和[行走奖励](https://github.com/ccrpRepo/AMP_mjlab/blob/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/tasks/amp_loco/mdp/rewards.py)中的躯干速度、骨盆稳定和支撑足滑移。已排除恢复专用根高度项、延迟奖励、跌倒初始化和起身数据。当前传感器只提供净接触力，未把非法触地当作自碰惩罚。保留机器人本身的自碰物理设置。
- 原任务和评测都将指令解释为骨盆航向系的水平速度，因此使用该航向变换躯干速度。水平与偏航误差宽度取 0.5，竖直和倾斜速度使用较宽的核。相比仅跟踪根速度，这会直接约束上身晃动。实际收益需在仿真中测量。
- 以 `WalkandRun` 的 7,417 帧复核左右踝中心的水平间距，1% 分位约 0.1505 m。初版只对低于 0.15 m 的间距惩罚，不强制维持某个站距。侧移并脚时需检查该项是否偏强。

### 公式和权重

设 c = ‖水平速度指令‖₂ + |偏航速度指令|。v 是按骨盆航向旋转后的躯干原点线速度。ωz 是躯干世界系偏航角速度，ωxy 是躯干局部横滚、俯仰角速度。下表权重为环境按控制周期积分前的值。

| 项 | 权重 | 每步计算 |
| --- | ---: | --- |
| track_torso_velocity | +1.0 | exp(−‖vxy−指令xy‖² / 0.5² − vz² / 1.0²) |
| track_torso_rotation | +1.0 | exp(−(ωz−指令z)² / 0.5² − ‖ωxy‖² / π²) |
| pelvis_stability | +0.5 | exp(−骨盆局部横滚、俯仰角速度平方和 / π²)，不惩罚纯偏航 |
| flat_orientation_l2 | −2.0 | 基座单位重力投影 xy 分量平方和 |
| idle_upper_body | −0.15 | 仅 c < 0.1，腰、肩、肘和腕相对默认关节角的绝对偏差和 |
| idle_legs | −0.02 | 仅 c < 0.1，髋、膝、踝相对默认关节角的绝对偏差和 |
| power | −0.001 | 29 个关节的力矩与角速度逐项相乘后取 L2 范数。隐式执行器力矩是估计值。 |
| joint_acc_l2 | −2.5×10⁻⁷ | 全部关节加速度平方和 |
| action_rate_l2 | −0.01 | 相邻两步原始动作差的平方和 |
| joint_pos_limits | −10 | 全关节软限位越界距离之和，Rev10 软限位因子 0.9 |
| foot_clearance_reward | +0.5 | 满足下述单支撑和指令条件时，exp(−((h − 0.08) / 0.05)²) × tanh(2u)，其他情况为零 |
| foot_slip | −0.25 | c > 0.1 时，各竖直净接触力 >10 N 的脚的足底中心水平速度平方和 |
| excess_foot_load | −0.003 | 双足竖直净接触力向量的 L2 范数减 500 N 后裁到 [0,400] N |
| feet_too_close | −2.0 | max(0, 0.15 m − 两踝 roll 连杆原点水平距离) |
| termination_penalty | −200 | 非超时终止指示量 |

摆脚奖励使用完整指令向量 (vx, vy, wz) 的二范数 > 0.1，包含原地转向。要求恰有一脚 `current_contact_time > 0`，另一脚未接触且 `current_air_time > 0`。h 为摆动踝减支撑踝的世界高度差，单位 m。u 为两脚世界系水平速度差的二范数，单位 m/s。双脚腾空、双脚支撑或双脚相对水平速度为零时该项都为零。它不会惩罚腾空，也不能保证左右交替。单脚支撑时反复摆动另一只脚仍有可能得分。

Rev10 足底接触球前后位置为 0.12 和 −0.05 m，最低 z 为 −0.035 m。以踝 roll 连杆局部 (0.035, 0, −0.035) m 作为足底中心，使用连杆线速度加角速度与世界系偏移的叉积。接触力为足地接触的近似。原地旋转只要指令超过阈值，也会计入滑移，不会被要求保持默认关节角。

```text
r_task = 0.02 × Σ(w × f)
r_style = softplus(D(normalized_pair))
r_total = r_task + 0.003 × m × r_style
```

m 为配对有效性乘指令覆盖权重。环境只积分一次，PPO 只加一次辅助奖励，超时价值补偿仍由 PPO 处理。摆脚奖励每步上限 0.01，正向任务项每步合计上限 0.06，终止项单步为 −4。D 的 logit 为 0 且 m=1 时风格项贡献约 0.00208。保留现有 BCE/log 风格奖励和判别器优化方式。风格系数为 0.0 时跳过动作库、RSI 和判别器，保留全部任务奖励。

保留 20 s 超时和躯干、肩、肘、腕、髋、膝指定刚体非法接触终止，接触阈值 1 N。保留材质、躯干质量、初态随机化和每 10–15 s 水平速度推扰。新版本的训练目录带 `G1OmniLocoAMP_LocoV2_Front_CmdV3_Clearance_RSI`，默认运行名为 `amp_obs368_scale1_walkandrun`。请用从头训练的运行做对照。

## 7. 测试、回归与验证边界

本轮使用 WalkandRun 重跑仓库检查及 CPU 测试。表中 Clip 02、Isaac Lab 配置隔离和模拟场景检查为前版记录。

| 实际执行 | 结果 |
| --- | --- |
| Windows `pattern`，Python 3.10.11，PyTorch 2.12.0+cpu | 133 项通过。验证旧目录只选择 WalkandRun，专家对与显式子目录逐元素相同。训练拒绝 PHP、多路径、伪装在 WalkandRun 目录中的 PHP 和旧混合库的判别器均值。 |
| RSI | 由 NPZ 记录的脚踝姿态独立复算全部 7,400 个重置高度，误差小于 3 微米。全部重置关节角和角速度满足 Rev10 URDF 硬限位，专家帧对与无 RSI 的加载结果逐元素相等。单测覆盖局部重置、0/0.5/1 概率、无效值、双速度旋转和计数。另载入本机 Isaac Lab 2.3.2 的真实四元数函数与替代场景，7,400 次姿态投影回 67 维特征的最大绝对误差小于 2.39 × 10⁻⁶。种子 42 的 4,096 次抽样中有 2,051 次命中。使用本机 configclass 和替代场景依赖核对了训练与 Play 默认值、字典覆盖和实例隔离。 |
| 摆脚奖励 | 新增 2 项单测，覆盖左右脚互换、传感器索引、相对高度与速度、纯转向、静止、双支撑、双脚腾空和计时未初始化。隔离加载 15 项奖励配置，使用 17 条 WalkandRun 的 7,417 帧位姿与速度验证摆脚项。以两踝高度差超过 2 cm 时较低脚支撑构造模拟计时，前进指令 0.8 m/s 时与独立公式最大差为 0。零指令和全腾空时均为零。NPZ 未提供真实足力，本机缺少 Isaac Sim，尚未实测仿真接触或步态。 |
| 无效 AMP 路径隔离 | 临时指定不存在的数据目录，再跑注册检查与旧 84 项，全部通过。验证旧测试进程未导入 `instinct_rl.amp_motion`。 |
| `scripts/check_repo.py` | 解析 284 份 Python 文件，34 个 Gym 注册，原五阶段 12 个和新增 AMP 2 个训练及 Play ID 齐全。两份 Rev10 URDF 各 35 个网格，5 份动作选择及 11 份 Baseline NPZ 完整。117 条 AMP 文件由独立清单测试验证。 |
| Clip 02 回归 | 363 帧、60 Hz，启动 0.726 s，入口 −0.987830 m，出口 +1.226418 m，与基线相符。 |
| 配置与接口 | 本地 Isaac Lab 2.3.2 的 configclass、字典和配置解析代码配合替代的缺失环境依赖做隔离验证。验证 PPO、AMP、Play 的有效算法配置、YAML 往返和嵌套配置隔离。云端真实 Gym 和场景仍待验证。 |
| 躯干前向扫描 | 使用本机 Isaac Lab 2.3.2 的真实配置类和网格函数，Gym 与场景依赖用替代接口。原 PPO 先载入和 AMP 先载入均通过。AMP 训练、Play 的 272 个局部坐标与原网格每行后 16 点最大绝对差约 2.24 × 10⁻⁸ m。验证了错误偏移、反序及错误点数会触发异常。 |
| 独立环境与奖励 | 前版先载入 AMP 训练与 Play，未导入旧环境或旧 OmniLoco Runner。使用 Isaac Lab 2.3.2 配置类与替代场景实例化后，对比原任务命令、动作、观测与终止。以 455 帧真实行走数据、模拟接触力、零力矩及合成动作和终止标志运行 14 项奖励，均返回形状 [455] 的有限值。7 项新增单测覆盖方向、姿态门控、功率、滑移、足距、载荷和注册。 |
| 参考和机器人特征 | 逐名重排与左右顺序、片段隔离、25/100→50 Hz、四元数反号、相同状态的局部速度和重力、非法输入、分层与混合指令降权均通过。WalkandRun 的 7,400×134 项特征均有限。 |
| 算法边界 | 验证首帧与后继帧、动作前指令、done/超时、全无效批次、风格只加一次、跨轮回报、零系数、空覆盖拒绝、不同数据统计及缺失状态拒绝。PPO 反传没有给 D 产生梯度。 |
| 指令课程 | 本地 Isaac Lab 2.3.2 真实命令基类配合替代场景，验证初、中、末和超出计划时限，分别为 [5,10]、[3.5,7.5]、[2,5]、[2,5] 秒。显式跨越定时边界，检查同一步局部重置、定时换令、首次采样、统计清零及恢复时限。原生 Runner 存档与读档测试覆盖周期标签与实际步数不一致、480 步接续到 528 步、旧版警告和零风格。 |
| 真实参考 + 合成向量环境 | 32 个并行输入，每轮 24 步，共 20 轮，使用真实 RSI 采样和模拟写入接口，观测及转移为合成数据。D 和 Actor 参数均变化，梯度、损失、统计有限。固定测试种子下末轮 BCE 0.475305，梯度惩罚 0.006105，PPO 总损失 0.028922。仅供检查数值链路。 |
| 存档与加载 | 368 维 AMP 权重恢复后继续更新。AMP Play 与 `TeacherAdapter` 的归一化和 29 维动作均值一致。评测脚本分别验证 368 维和 623 维教师，并确认两个版本的权重交叉加载均被拒绝。原 Stage 2 未运行。 |
| 评测逻辑 | 14 组 × 2 副本 × 400 步合成轨迹通过，检查种子、摔倒与超时、滑移、动作变化、停车再走、转向角环绕、恢复及三类支撑筛选。 |

复现 WalkandRun 的 20 轮 CPU 验证可在 Windows PowerShell 中运行以下代码。环境变量仅在子进程中生效。实际单测使用临时权重并在退出后销毁，不形成可部署模型。

```powershell
$py = (Get-Command python).Source
& $py -B -c "import os, unittest; os.environ['AMP_MOTION_DIR']='data/amp_locomotion/WalkandRun'; os.environ['AMP_CPU_SMOKE_ITERS']='20'; unittest.main(module=None, argv=['unittest','discover','-s','scripts/tests'])"
```

本地识别到 AMD Radeon Graphics，无 `nvidia-smi`，WSL 未装 Linux 发行版。`python -B -m scripts.check_install` 在 `Missing required package: isaacsim` 停止。已有 Python 进程未匹配训练脚本或 Isaac。本次没有连接云端，没有安装模拟器、驱动或改动用户环境。尚未执行真实 Isaac Lab 训练、真机/仿真步态评价、GPU 显存与吞吐测量、旧 PPO 仿真短回归。现有本地权重与导出包不能替代已核验的 OmniLoco 对照。

## 8. 训练、续训、回放与评测

[操作指南](stage1a_amp.md)包含数据准备、配置检查、32 环境 20 轮冒烟、读档追加 2 轮、隔离目录旧任务短回归及后续 Stage 2 接口。指定实际空闲卡。混合库旧权重可继续 Play 和评测。新实验不能从旧混合库断点恢复，续训只使用同一版 WalkandRun 的权重。

```bash
# 在仓库根目录执行
conda activate isaaclab
MOTIONS="$PWD/data/amp_locomotion/WalkandRun"
TRAIN=Instinct-Unified-OmniLoco-AMP-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-G1-Play-v0
GPU=0
AMP_MOTION_DIR="$MOTIONS" python scripts/tools/audit_amp_motions.py

# 正式训练
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --headless --num_envs 4096 --max_iterations 20500 --seed 42

# 用实际运行目录替换占位符。下列命令按需分别执行。
RUN="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp/<正式运行目录名>"
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --headless --num_envs 4096 --resume --max_iterations 1000 \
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

1. **先做云端验收。** 核实源码完整、GPU 空闲、编辑安装、数据清单与两条路线配置隔离。按指南跑真实 20 轮和短恢复，确认原 PPO 独立启动。查看 `Step/AMP/valid_fraction`、`eligible_fraction`、`coverage_weight`、每步及 `Train/AMP/return_*` 回报、`Train/amp_updates`、两类 logit、BCE 与梯度惩罚。没有完成回合的轮次不记回合均值。原 episode 奖励分项仍独立记录。
2. **用相同的评测协议选择权重。** 14 组各 8 s，3 s 和 5 s 切指令，受推组在 3 s 施加随机水平 0.5 m/s 速度增量。比较初始状态摘要和推扰向量，再看各指令速度 RMSE、摔倒、超时、非有限值、踝部滑移代理、动作差 RMS、停车距离、转向误差和恢复率。评测与滑移惩罚均以竖直力 >10 N 判接触，摆脚奖励使用接触传感器的计时状态。评测报告接触踝质心水平速率，训练惩罚足底中心水平速率平方。新旧路线的奖励公式不同，报告以 `task_reward` 标记当前评测配置及权重，不能用 `task_return` 比较新旧策略。终止后不把重置状态计作成功样本。
3. **检查数据覆盖与判别器过拟合。** 11 个分层的采样占比和风格门控与旧版相同，但可用专家对从 78,342 降至 7,400。留意两类 logit 是否迅速分离、加权风格奖励是否接近零。原地左转没有持续样本，应与右转分开报告。若仍出现跳跃，先对照足部支撑时序和任务回报中风格项的相对量级。
4. **支撑采样只作候选。** 仅收集前进组 1 s 后、全程存活、水平与偏航误差各 ≤0.2、重力 z <−0.95 且有支撑的时刻。核对左、右、双支撑数量和接触稳定性后再用于后续研究。当前没有实施 Climb58 解耦、过渡、地形扩展、视觉蒸馏或实机部署。
5. **对照半蹲跳跃。** 观察 `Episode_Reward/foot_clearance_reward/sum`，同时查看评测 `cases.forward.steady` 的单支撑占比、水平速度误差和足滑。有效步中的双脚腾空占比可由 1 减单支撑和双支撑占比得到。对比左右脚是否实际轮换，排查单脚悬摆。相同种子和并行数下使用 `env.rewards.foot_clearance_reward.weight=0.0` 可关闭新增项。
6. **判断持续屈膝是否改善。** 对相同速度指令下的 Play 导出 `--states`，比较单支撑时支撑侧膝角分布、双膝同时明显弯曲的比例及骨盆高度，结合速度误差和存活率解释。采集过滤会排除失败轨迹。按指南分别恢复旧风格系数或关闭 RSI，可区分两项改动的影响。
