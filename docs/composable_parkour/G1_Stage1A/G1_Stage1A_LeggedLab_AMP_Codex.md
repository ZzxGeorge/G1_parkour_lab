# G1 Stage 1A 迁移任务书 · Legged Lab AMP 全向行走教师

**执行对象**　直接在本地 `ZzxGeorge/G1_parkour_lab` 工作的 Codex  
**基线名称**　`stage1a_legged_lab_amp_flat`　｜　**版本**　v1.0，2026-12-23  
**算力**　单张 RTX 4090 或 L40　｜　**交付范围**　代码、测试、使用说明和实测报告

> 请直接完成迁移并运行本机能做的检查。用户已经选择在同一个仓库新增独立的 Stage 1A。保持现有 Isaac Lab 环境，保留原始 OmniLoco、旧 AMP、Fusion 及所有越障阶段。不要停在方案设计或脚手架。不要自动开始正式长训、实机运行、提交或推送。

## 1. 本次只做一件事

将 [Legged Lab 固定版本](https://github.com/zitongbai/legged_lab/tree/4a51f6b37547e84de53f6a430c76b940c09fb01c) 中默认的 **`LeggedLab-Amp-G1` 平地任务 + `PPORunnerCfg` + PPOAMP / LSGAN** 端到端迁入当前项目。实现从原始专家数据到训练、断点续训、无专家库回放、固定指令评测、冻结教师推理和导出的完整链路。适配目标为当前 Isaac Lab 2.x / Isaac Sim / PhysX，按上游平地任务的训练语义对齐。物理后端不同，验收以同一输入下的计算、接口、状态时序与实际行为记录为依据，不要求跨求解器逐帧一致。

用户已有策略前进比较自然，但固定给 `(-0.3,0,0)` 或 `(-0.5,0,0)` 时常站着或原地碎步，侧移也不稳定。首轮要能判断原版方案在本项目中的表现。**先保持上游默认训练分布，固定后退只用于评测。** 不加入 WalkandRun、PHP、Fusion 筛选和重采样、按指令匹配 RSI、自定义后退奖励、步频模板、速度课程和已有动作保持损失。暂不移植感知版、地形生成器、WGAN、蒸馏任务或多卡功能，不修改 Stage 1B 至 Stage 5。原有任务继续各自可用。

### 1.1 先锁定版本，保留用户现场

1. 阅读仓库约定、`docs/setup.md`、`docs/composable_parkour/G1_Stage1A/`、`scripts/check_repo.py`、`scripts/instinct_rl/{train,play,eval_amp_fusion,amp_fusion_eval}.py`、现有任务注册和机器人资产。记录 `git status --short`、HEAD、原有未提交改动、Python 与关键包版本及导入路径。不要重置、切换、拉取覆盖或整理用户已有改动。
2. 对照的[目标仓库快照](https://github.com/ZzxGeorge/G1_parkour_lab/tree/0219f80f3e19d92427f68717f628c8592dfca2a3)是 `0219f80f3e19d92427f68717f628c8592dfca2a3`。[安装记录](https://github.com/ZzxGeorge/G1_parkour_lab/blob/0219f80f3e19d92427f68717f628c8592dfca2a3/docs/setup.md)为 Linux、Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2.post1、PyTorch 2.7.0+cu128。以本地训练机实际可用版本为准。开发机只有 CPU 时按该记录兼容，标明待训练机验证项。
3. 上游固定到 `4a51f6b37547e84de53f6a430c76b940c09fb01c`。优先读已有对应源码，也可在仓库外的临时目录获取该提交，仅取必要文件和资产。上游 `pyproject.toml` 要求 Python 3.12、Isaac Lab 3.0.0，`uv.lock` 锁定 `rsl-rl-lib==5.5.1`。保留新算法，重做 2.x 接口。不要在原环境执行上游 `uv sync`、全量安装或升级 Torch、Isaac、CUDA、RSL-RL、TensorDict 等共享依赖。
4. 写出 `upstream_map.md` 或同等表格，逐模块列来源文件、提交、落地文件、保留行为、必要偏差及对应测试。迁移或改写的文件保留原版权与 SPDX，标记改动，随附适用许可和声明。上游有 `LICENCE` 与 `LICENSE-BSD-3-Clause`，若移植 RSL-RL 源码另保留其许可。记录 MotionDecode / CMRobot、Legged Lab 选段及 Unitree 资产来源，分别核查数据和资产条款，不重复提交第三方原始数据或整个上游仓库。

### 1.2 以这些源码为准

以下路径相对上游 [src/legged_lab](https://github.com/zitongbai/legged_lab/tree/4a51f6b37547e84de53f6a430c76b940c09fb01c/src/legged_lab)。先看实际注册的 flat 配置，通用类默认值有多处会被覆盖。

| 核对内容 | 上游文件 |
|---|---|
| 任务和实例参数 | [env_cfg.py](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/src/legged_lab/tasks/amp/config/g1/env_cfg.py)、[rsl_rl_ppo_cfg.py](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/src/legged_lab/tasks/amp/config/g1/agents/rsl_rl_ppo_cfg.py)、同目录注册 |
| G1、命令、观测与事件 | `robots/{unitree,constants}.py`、`envs/mdp/{commands,observations,events,rewards}.py` |
| 复位、对称性、奖励与专家编码 | `tasks/amp/mdp/{events,observations,rewards,demonstrations,symmetry}.py` 及导入的 Isaac Lab 源函数 |
| 动作数据与环境 | `motion_lib/runtime/`、`managers/motion_data_manager*.py`、`envs/manager_based_amp_env*.py` |
| PPO + AMP | [ppo_amp.py](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/src/legged_lab/algorithms/rsl_rl/amp/ppo_amp.py)、同目录 `discriminator.py`、`storage.py`、`config.py` 及 [RSL-RL 5.5.1](https://pypi.org/project/rsl-rl-lib/5.5.1/) |
| 测试和版本差异 | 上游 `tests/test_amp_*.py`、`test_link_velocity_*.py`、`test_play_reset.py`、[Isaac Lab 2.3.2 环境步进](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/envs/manager_based_rl_env.py) |

## 2. 隔离边界与实现路线

**首选结构**　新包与 `instinctlab`、`instinct_rl` 同级。新脚本仅对本进程加载新包，独立启动 AppLauncher，随后显式导入新注册模块。准备数据、纯算法测试和检查点解析应支持无 Kit 的 Python 进程。

| 入口或资源 | 建议固定名称 |
|---|---|
| 独立 Python 包 | `source/g1_legged_amp/g1_legged_amp/`，含注册、环境、机器人、数据、PPOAMP、推理模块 |
| Gym 训练与回放 | `G1-Stage1A-LeggedLab-AMP-v0`、`G1-Stage1A-LeggedLab-AMP-Play-v0` |
| 命令入口 | `scripts/legged_amp/{prepare_data,check,train,play,eval,export}.py` 和 `smoke.sh` |
| CPU 测试 | `scripts/legged_amp/tests/`，独立运行，避免给旧测试增加新依赖 |
| 日志与检查点 | `logs/legged_amp/stage1a_legged_lab_amp_flat/<run_id>/`，短验收另用独立临时目录 |
| 缓存 | `.cache/g1_legged_amp/<数据指纹>/`，按需新增局部忽略规则 |
| 说明与报告 | `docs/composable_parkour/G1_Stage1A/stage1a_legged_lab_amp.md` 和 `stage1a_legged_lab_amp_report.md` |

- 旧 `scripts/check_repo.py` 在导入 `instinctlab` 时会查每个注册项的 `instinct_rl_cfg_entry_point`。新包自行注册，用独立的配置解析和检查。不要把新任务挂进旧的自动导入链，不伪造旧键、不放宽原检查器。新入口必须能从仓库根直接运行，所有路径相对项目或显式参数解析。
- 保留旧 `train.sh`、`play.sh`、`scripts/instinct_rl/`、`scripts/sim2sim/`、原有配置、奖励、动作文件、日志查找和 checkpoint 行为。新包不可向旧类写入属性或替换全局函数。原注册列表和旧任务解析值在导入新包前后均保持一致。无需为了加入新任务改根目录默认训练流程。
- **算法优先级**　把上游 PPOAMP、判别器、history、replay、symmetry 和专家编码迁至新包。优先用兼容的 RSL-RL 5.5.1 加本任务私有的配置与 VecEnv 适配器。核对实际导入版本、文件路径、TensorDict、环境接口和 Torch。已有训练环境若有其他 RSL-RL，优先用新入口进程专属的隔离依赖目录或独立环境，保证旧进程解析不变。不要让同一进程先后加载两个同名库。
- 如果依赖确有冲突，在新命名空间移植该版本的最小单卡 PPO、模型、归一化、对称扩增、rollout 和 runner 路径，对照相同输入验证数值与更新时序。只维护一条实际运行的训练链，不建立两套后端。不能直接把新配置交给原 Instinct-RL 或 Fusion learner。不得要求训练时能访问上游源码目录、联网或启动 Newton。
- 提供独立依赖说明、版本锁定和 `check` 输出。数据准备可使用隔离的 PyArrow，训练和推理不强制安装 LeRobot 或 PyArrow。缺数据时报出准备命令，缺 GPU 时继续完成可验证的实现。

## 3. 原始专家库与采样

已按固定提交比对目标仓库内两份实体文件与上游 Git LFS 指纹。优先只读使用 `data/amp_fusion/motiondecode/`，支持 `--md-root` 指向同格式目录。它包含本任务需要的原始数据，未必有完整的 LeRobot 元数据树。可以离线读取两份文件，按下述语义构建独立的无 pickle 缓存。不要依赖 Fusion 的 `v1/poses.npz`、`manifest.json` 或 `G1_FUSION_MANIFEST`。

| 相对路径 | 字节 | SHA-256 |
|---|---:|---|
| `meta/info.json` | 4,097 | `cb7a7742a9e934124060de103a5d79fc3f7e0c4c67a4c58cc28020bc7c20b286` |
| `data/chunk-000/file-000.parquet` | 8,431,196 | `afd35359c407f894f9920656b9f45c72cd944656747fd34ac4a99e0bad045bb2` |

1. 校验 SHA、实体文件、50 Hz、160 段 × 151 帧共 24,160 帧，按 `episode_index,frame_index` 排序，检查时间、字段形状、有限值、单位四元数、关节名称和顺序。缺失时支持从[上游数据目录](https://github.com/zitongbai/legged_lab/tree/4a51f6b37547e84de53f6a430c76b940c09fb01c/datasets/lerobotv3_data/g1_amp_motiondecode_50hz)显式获取到独立缓存。拒绝 LFS 指针和错版文件。缓存清单包含原始哈希、编码版本、关节顺序及采样规则，可重复生成和校验。
2. 读取 `motion.root_link_{position,quaternion,linear_velocity,angular_velocity}_w`、`motion.joint_position`、`motion.joint_velocity`。直接使用提供的速度列，不重新差分、平滑或裁剪。数据四元数为 XYZW，Isaac Lab 2.x 使用 WXYZ，边界只转一次。根速度是世界系中根链接原点的速度。D 的角速度用完整根姿态逆旋转到机体系。
3. 复位与专家取窗分别使用独立、可复现的随机流。两者均按全库帧均匀有放回抽取，彼此和指令独立。专家每次选锚点 t，对同一段取 `[t−3,t−2,t−1,t]`，对应 `[-0.06,-0.04,-0.02,0]` 秒，nearest + clamp。t=0 得 `[0,0,0,0]`，t=2 得 `[0,0,1,2]`。保留 24,160 个锚点，不跨片，不删除片头。训练时批量张量索引，避免每步读 Parquet。
4. 原版保留第 152–159 段静止样本及第 137 段。后者左腕 yaw 在 55→56 帧跳变约 −1.56625 rad，审计输出异常和关节限位情况，首轮不套用 Fusion 清洗。若 PhysX 实测因某帧无法初始化，保留原版设置与复现证据，将必要处理做成显式命名的偏差并单列影响，禁止无声改变专家分布。

### 3.1 真实数据回归样例

以下数值由本任务书对上述 Parquet 离线复算，使用零基索引、上游关节顺序、未归一化特征。建议 float32 对照绝对容差 `1e-5`。这些是示范帧，不代表训练策略的表现。

| 样本 | 应得到的数值 |
|---|---|
| episode 20，frame 75，原始 XYZW | `[-0.00367743, 0.01892870, 0.73422998, 0.67862701]` |
| 同帧世界系根角速度 | `[0.29197404, -0.08864424, 0.21255662]` |
| 同帧 D 前 3 维，机体系根角速度 | `[-0.11797143, -0.27922289, 0.21541656]` |
| episode 16，锚点 75，四帧左膝 q | `[0.91153503, 0.93381041, 0.94497722, 0.94635600]` |
| 同一窗口左膝 dq | `[1.11376941, 0.55834055, 0.06893873, -0.95655918]` |

用这两条测试发现四元数错序、关节错位、重复做差分、角速度坐标系和时间顺序错误。把任一真实帧送入仿真特征编码的纯张量入口，比较全部 61 维与专家编码，不能只比较形状。

## 4. Isaac Lab 2.x 与 PhysX 适配

### 4.1 环境、资产和动作

| 项目 | 对齐目标 |
|---|---|
| 仿真 | 平面，`sim.dt=0.005`，decimation 4，控制 50 Hz，渲染间隔 4。训练 20 s，默认 4096 环境，间距 2.5 m，数量可调 |
| 物理 | 采用上游 PhysX 分支可对应参数。自碰撞开，求解迭代 8/4，重力开，刚体线性及角阻尼 0，最大去穿透速度 1.0，软关节限位系数 0.9。核对 `gpu_max_rigid_patch_count=10*2**15` 和本地确定性选项 |
| 地面及接触 | 静、动摩擦各 1.0，摩擦和恢复系数组合模式 multiply。全身 ContactSensor 每 0.005 s 更新，history 3，跟踪接触/腾空时间 |
| 动作 | G1 29 个关节，`q_target=q_default+0.25*a`，上一动作保存 actor 原始动作。上游默认 `clip_actions=None`，不额外加 tanh、旧 1.0 缩放、滤波或延迟 |
| 默认姿态 | 根高度 0.8 m。双髋 pitch −0.1，膝 0.3，踝 pitch −0.2，肩 pitch 0.3，肩 roll 左 +0.25、右 −0.25，肘 0.97，腕 roll 左 +0.15、右 −0.15。其余关节 0，速度 0 |

上游 `src/legged_lab/data/Robots/Unitree/g1/usd/g1_29dof_rev_1_0/` 的主 USD 和 `configuration/` 依赖需同时为 LFS 实体。优先核对其 Isaac Sim 5.1 可加载性。若未具备该资产，可用目标仓库 `source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf` 独立转换。两仓库对应 URDF 已对照，忽略文件末尾空白后内容一致。仍需检查转换后的质量、惯量、限位、足底碰撞体、自碰撞及接触名称，独立缓存，禁止覆盖旧资产。

**执行器**　按 `robots/unitree.py` 的四组 `ImplicitActuatorCfg` 设置，统一 armature 0.01。映射本地的 `effort_limit_sim`、`velocity_limit_sim` 等字段，导出运行时逐关节实际配置。不要误用上游另一个文件中的延迟 PD 模型。

| 关节 | 力矩上限 Nm | 速度上限 rad/s | Kp / Kd |
|---|---:|---:|---|
| 髋 pitch、髋 yaw / 腰 yaw | 88 | 32 | 髋 100 / 2，腰 200 / 5 |
| 髋 roll / 膝 | 139 | 20 | 髋 100 / 2，膝 150 / 4 |
| 肩、肘、腕 roll / 踝 / 腰 roll、pitch | 25 | 37 | Kp 均 40，Kd 分别 1 / 2 / 5 |
| 腕 pitch、yaw | 5 | 22 | 40 / 1 |

**关节顺序**　以 `robots/constants.py::G1_29DOF_JOINT_ORDER` 为新策略的公开顺序，验证与数据字段名称一致。2.x 的内部 DOF 顺序可能不同。启动时由真实名称构造双向置换，验证 29 项唯一、完整、往返恒等。观测、动作、默认姿态、镜像、RSI、D、导出用同一公开顺序，仅在边界转换。动作管理器要显式保证作用顺序，逐关节单位脉冲验证实际目标。关节、机器人 body 和接触传感器 body 各自按名解析，不能共用索引。

### 4.2 新旧 API 映射

| 上游做法 | 目标版本落地 |
|---|---|
| Newton、PhysX preset 和 3.x launcher | 使用本地 AppLauncher、ManagerBasedRLEnv、SimulationCfg、PhysxCfg、UsdFileCfg 和本地刚体属性。仅在需要 GUI 时初始化相机 |
| 数据属性 `.torch`、写接口 `*_index` | 2.x 原生 torch.Tensor。按实际签名调用 `write_root_link_pose_to_sim`、`write_root_link_velocity_to_sim`、`write_joint_state_to_sim`，只更新指定 env_ids |
| 根链接与质心 | 使用 `root_link_lin_vel_b/w`、`body_link_lin_vel_w`。2.x 的 `root_lin_vel_w` 常指质心，不能直接替换。若只能写质心速度，用 `v_com = v_link + ω × (p_com − p_link)`，先更新姿态，避免重复换算 |
| 接触历史 | 2.x 核对 `net_forces_w_history` 的法向力语义，布局 `[N,T,B,3]`。按上游每个奖励的范数或正 Z 规则分别处理 |
| 终止观测 | 2.x 同一步内自动 reset。按第 6.2 节在重置前捕获干净 D 帧，不能只加一个 3.x 配置字段 |
| 奖励、命令和事件 | 对照上游函数计算，单独适配旧版本缺失的函数、统计字段和签名，不能因导入失败退回旧任务同名实现 |

### 4.3 观测与历史

| 消费者 | 输入顺序 | 维数 |
|---|---|---:|
| Actor / `policy` | 机体系根角速度 3、去 yaw 姿态 6、当前指令 3、绝对 q 29、dq 29、上一动作 29。各项 5 帧 | 495 |
| Critic / `critic` | 首项为机体系根链接原点线速度 3，其后同 Actor 的干净信号。各项 5 帧 | 510 |
| 判别器 / `disc` | 机体系根角速度 3、绝对 q 29、dq 29，环境只出干净单帧 | 61，算法取 4 帧共 244 |

- Actor 和 Critic **逐项先堆五帧再拼接**。每项从旧到新。Actor 的半开区间依次是 `[0,15)`、`[15,45)`、`[45,60)`、`[60,205)`、`[205,350)`、`[350,495)`，当前指令为 `obs[:,57:60]`。构造每时间步、每关节值都不同的测试，检查历史顺序、局部 reset、换令与无噪声推理。不能将五个 99 维整帧直接拼接。
- 姿态用 `R = matrix(conjugate(yaw_quat(q_root)) ⊗ q_root)`，取第 0 与第 2 列依次拼接。纯 yaw 旋转时应接近 `[1,0,0,0,0,1]`。q 直接用绝对关节角。
- 训练时 Actor 对角速度、姿态、q、dq 分别加对称均匀噪声，半宽 0.2、0.05、0.01、1.5。指令与动作不加噪。Critic 和 D 始终无噪。无高度扫描、相位、参考动作或额外速度输入。新 episode 首帧平铺，旧帧不残留，换指令不清历史。

### 4.4 指令、随机化和重置

1. 保持 `base_velocity`，每 3–6 s 重采样。一次互斥分组为站立 15%、原地转向 17%、低速 23%、普通 45%。全范围 vx ∈ [−1.25, 1.65]、vy ∈ [−0.65, 0.65] m/s，wz ∈ [−1.55, 1.55] rad/s。站立三轴归零。原地转向平移归零，等概率正负、幅值 [0.25, 1.55]，绕过 heading。
2. 低速 vx ∈ [−0.4, 0.4]、vy ∈ [−0.3, 0.3]。普通和低速按目标 heading ∈ [−π,π] 更新 yaw 速率，`heading_command=True`、`rel_heading_envs=1`、刚度 1.0，先 wrap 误差再限幅，低速进一步限制到 ±0.8。重写 2.x 中缺失的累计误差和步数统计，不能直接依赖 3.x 私有字段。测试实际生效指令与分组频率。
3. 启动时全身刚体静、动摩擦各 [0.3,1.0]，恢复系数 0，64 桶。躯干 `torso_link` 质量增量 [−1,3] kg。每 5 s 给根链接世界系 x、y 速度各加均匀 [−0.5,0.5] m/s 的扰动，保留其他分量。
4. 训练复位 20% 用配置默认状态，80% 采用同一专家帧的根姿态、根世界系速度和 q、dq。根 XY 置于各自环境原点，z 为该帧高度加环境 z 再加 0.10 m。两个 `use_motion_root_*` 开关均为真时，不能再叠加配置里备用的 `pose_range`。默认姿态复位不加这 0.10 m。首次写入后核对实际姿态和速度，测试未选中环境不变。
5. 普通 Play 保留上游随机速度与 heading，默认姿态起步，关闭 RSI、推扰、质量与材料随机化，使用确定性均值动作。回放时关闭观测噪声，并记录和上游解析值的差异。普通 Play 可保留 10 s 回合，固定评测按场景长度另设超时。

## 5. 任务奖励与终止

按 flat `RewardsCfg` 实现全部 **21 项**。权重列为乘控制周期和 AMP 混合之前的值。导出解析后的奖励函数、参数、作用关节或 body、权重和有效状态，以源码逐项核对。同名项要验证坐标系、门控和求和方式。

| 上游项 | 权重 | 必查行为 |
|---|---:|---|
| track_lin_vel_xy_exp | +1.5 | 根链接世界线速度只去 yaw，XY 带符号向量误差，`exp(−(e_x²+e_y²)/0.35²)` |
| track_ang_vel_z_exp | +2.0 | 世界 Z 角速度，std 0.35 |
| flat_orientation_l2 / lin_vel_z_l2 / ang_vel_xy_l2 | −1 / −1.5 / −0.05 | 机体系投影重力 XY、根链接局部 vz、局部角速度 XY |
| dof_torques_l2 / dof_acc_l2 | −2e−6 / −1.25e−7 | 力矩限髋膝踝，关节加速度限髋膝 |
| action_rate_l2 / dof_pos_limits | −0.005 / −1 | 原动作变化，位置软限仅踝 pitch、roll |
| joint_deviation_hip / legs / arms / waist | −0.5 / −0.5 / −0.05 / −0.1 | 四项独立。髋 yaw、roll 一组，髋 pitch、膝、踝一组。各组仅站立指令下计算相对默认姿态 L1 |
| stand_still_stability | +1.5 | 站立门控，双脚各自历史正 Z 峰值 >10 N，根链接三维线速度和角速度的指数项，std 为 0.15、0.3 |
| feet_air_time | +2 | 平移范数 >0.1 或角速率绝对值 >0.2，恰好单脚支撑，取支撑时长和摆动时长中较小者，封顶 0.35 s |
| feet_slide / feet_contact_spin | −0.75 / −0.3 | 接触脚踝 roll 链接原点世界系平移 XY 速度范数、世界 Z 角速度绝对值，逐脚求和 |
| feet_flight | −2 | 两脚在历史内均无超过 1 N 的法向力范数才罚，核对上游 `desired_contacts` 的含义 |
| undesired_arm_contacts / undesired_knee_contacts | −1 / −5 | 肘及腕、双膝分别统计历史力范数超过 1 N 的 body 数 |
| termination_penalty | −200 | 实际失败终止，单纯 timeout 不罚 |

- 站立门控取 `||cmd_xy|| < 0.06 且 |cmd_wz| < 0.06`。所有接触项按各自历史与阈值计算。平移跟踪单测固定 `vx_cmd=−0.5`、vy=0，分别输入 −0.5、0、+0.5 m/s，奖励必须严格递减。增加 yaw 90° 场景，防止把世界系负 x 当后退。
- 终止条件为超时、根倾角超过 π/4、根高度低于 0.2 m、pelvis 或 torso_link 非法接触超过 1 N。平面不启用地形越界。保留 terminated 与 truncated 的区别，并测试不同原因对应的惩罚和 bootstrap。

## 6. 算法、时序和存档

### 6.1 PPO 与左右对称

| 项目 | flat 默认设置 |
|---|---|
| 网络 | Actor 与 Critic 分开，MLP [512, 256, 128]，ELU，均关闭观测归一化。Actor 为 29 维高斯均值，逐动作维度的状态无关可学习标准差，`std_type=scalar`，初值 1.0 |
| 采集 | 每环境 24 步，训练上限 50,000 轮，每 200 轮保存，允许命令行覆盖，结束时总是保存 |
| 优化 | Adam，5 epochs × 4 minibatches，初始 lr 1e−3，adaptive，目标 KL 0.01，γ=0.99，λ=0.95 |
| 损失 | PPO clip 0.2，clipped value loss 开启，value 系数 1.0，entropy 0.01，Actor 与 Critic 分别裁剪梯度范数至 1.0。优势按整批 rollout 标准化 |
| 对称 | `use_data_augmentation=True`、`use_mirror_loss=True`、`mirror_loss_coeff=0.1` |

- 镜像规则逐项作用于所有历史帧。角速度符号 `(-,+,-)`，线速度 `(+,-,+)`，指令 `(+,-,-)`，去 yaw 姿态两组均为 `(+,-,+)`。q、dq、上一动作与输出动作均按左右名称互换，腰部映射自身，roll 和 yaw 变号。双重镜像必须还原。
- PPO minibatch 追加镜像样本，复制 old log-prob、value、advantage、return。仅原样本参与 KL 与熵统计。镜像损失取 `MSE(μ(M_obs(o)), stopgrad(M_act(μ(o))))`。D 回放保留真实窗口，不喂 PPO 扩增副本。若直接使用 RSL-RL 对称扩展，避免再手动扩增一次。
- 兼容实现须对照 RSL-RL 的自适应学习率、优势、梯度裁剪、采样标准差与损失归约。用固定 minibatch、固定权重、禁随机采样的单步对照，不能用“能跑 PPO”代替对齐。

### 6.2 保留真实终止帧

上游依赖 `compute_final_obs=True`。本地 2.x 的 `step` 先算 reward 和 done，随后自动 reset 再返回初始观测。把复位帧送进上一回合的窗口会在判别器里制造假动作。

1. 仅在新环境子类处理。每步清除上一步的终止缓存。在真实 step 触发的 `_reset_idx` 入口、任何 reset 事件或写入之前，从干净状态构造 `disc` 并 clone。可使用 `compute_group("disc", update_history=False)` 或同一无副作用特征函数。初始及手工 reset 不生成假终止。不要额外推进全组观测历史。
2. 适配器保持 `terminated`、`truncated`、`done=terminated|truncated` 和 `time_outs`。上游 `DiscriminatorHistory` 需要完整 `[N,61]` 的 `extras["final_obs"]["disc"]`，仅 done 行有效。若内部仅缓存部分行，需按 env_ids 还原。任一 done 缺终止帧直接报错。
3. 上一步历史为 `[a,b,c,d]`，未结束环境本次输出 e，则本步窗和后续历史均为 `[b,c,d,e]`。结束环境真实末帧 f、返回复位帧 r，则计分并放入 replay 的窗为 `[b,c,d,f]`，下一步初始历史为 `[r,r,r,r]`。窗口不得与后续原地更新共享可变存储。初始 D 帧也平铺 4 次。不要在 rollout 边界或换令时清历史。
4. 用包含“继续 / 跌倒 / 超时”三行的单测及仿真中一次受控异步终止检查真实末帧。核对下一步无旧末帧、无跨回合样本，未终止环境历史只前进一次。

### 6.3 判别器、风格奖励与优化顺序

D 输入 `[B,4,61]`，共享每帧 61 维统计后按时间展平，网络 `244 → 1024 → 512 → 1`，隐藏层 ELU、输出线性。执行时按以下次序，`task_step` 为 RewardManager 已乘 dt 的结果，`d` 为每环境一个原始分数。

```python
# 单位是每控制步，所有参与混合的量统一为 [N]
style_step = step_dt * 2.0 * clamp(1.0 - 0.25 * (d - 1.0)**2, min=0.0)
mixed_step = 0.5 * task_step + 0.5 * style_step

# LSGAN 与对专家输入的梯度惩罚
loss_d = 0.5 * (mean((d_agent + 1)**2) + mean((d_demo - 1)**2))
gp = 40.0 * mean(sum_over_time_and_features(grad_x_demo_norm_D**2))
loss_total_d = loss_d + gp
```

- 风格打分在 no-grad 下进行，单步上限 0.04，混合后最多贡献 0.02。测试分数 `[-1,0,1,3]` 对应 `style_step=[0,0.03,0.04,0]`，防止重复乘 dt、颠倒符号或 `[N,1]+[N]` 广播。不要改变任务奖励本身的统计口径。
- 混合后交给 PPO 存储并计算 GAE。按 RSL-RL 5.5.1 的无限时域约定，对 `time_outs` 仅补一次 `γ·transition.values·time_outs`，其中 value 来自该步动作前的观测。不要用 reset 后的价值，也不要在 wrapper 和 PPO 两处重复补偿。真实失败和纯超时分开测试。
- Agent replay 保存最近 24 个控制步的所有环境四帧窗，默认容量 `24*N`。先完成 PPO 更新，再按 `range(0, 5*4, 5)` 更新 D，默认每轮 **4 次**。每次两侧各 `min(2048,24*N,replay_capacity)` 个窗口。agent 一批内无放回，专家有放回，先完成当前 rollout 写入。32 环境短测每侧 768 个。
- D 单独 Adam，lr=1e−5，trunk/head 的 weight decay 分别 1e−4 和 0.1，梯度范数上限 1。梯度惩罚只对归一化专家输入求导，保留二阶计算图。不在 PPO 优化器中重复包含 D 参数。
- D 使用 `EmpiricalNormalization(61, eps=0.01, until=100_000_000)`。每次打分与两侧标准化使用同一当前统计，`(x-mean)/(std+0.01)`。只在每次 D optimizer.step 后以原始 agent 批展为 `[4B,61]` 更新总体统计。专家、推理与纯打分都不更新。检查一次常规 rollout 后计数增加 `4×4×B`，达到上限时按源码停止更新。

### 6.4 断点、日志和冻结教师

- 训练日志同时记录原任务奖励、style、混合值、各加权分项、D 两侧分数、loss、GP、更新次数、RMS 计数、PPO 各损失、KL、lr、探索 std、镜像损失、指令分组、实际 RSI 比例、终止原因、吞吐及显存。每次保存解析配置、版本、种子、提交、资产与数据指纹、观测和关节顺序。把后退、左右移、前进的实际样本数和有符号跟踪分开记录。区分 vx 为负的混合指令和接近纯后退的样本，在报告中说明分桶阈值。没有纯后退样本时显示样本不足。
- 断点保存 actor、critic、探索参数、PPO optimizer 和当前自适应 lr、D 及其归一化缓冲、D optimizer、完成轮数、累计控制步和上述元信息。区分恢复训练与只读推理。明确保存编号是 iteration 索引还是已完成轮数，追加 2 轮必须实增 2 轮。恢复时环境、在线历史与 replay 重新初始化，不能声称逐步无缝重现。验证模型、统计和优化器刚载入时数值一致。
- 使用专属格式标识，错误路线、缺失 D 的训练断点、关节顺序或输入结构不兼容必须有清晰报错。不要自动扫描旧日志选最新文件。新训练和续训用不同输出目录，不覆盖输入权重。旧 AMP、Fusion 的宽松续训逻辑不自动继承。
- 实现独立 `FrozenTeacher`，加载 actor 取均值、冻结梯度，支持批量环境与按 env_ids 清历史。提供 495→29 的确定性导出，至少一种可运行格式（优先 ONNX，若缺运行依赖可先 TorchScript），同时给出外部历史构造器、关节名、默认姿态、尺度、频率和上一动作约定。逐步比较训练 actor、回放、冻结教师和导出输出，包含转向、换令、部分 reset，记录最大绝对误差，float32 目标 ≤1e−5。
- 推理不得构造 D、专家 sampler 或训练 runner，不依赖 Parquet、动作缓存和 RSI。旧 623 维教师、368 维 AMP/Fusion 及其 MuJoCo 脚本不能直接解释 495 维五帧策略。为未来 Stage 2 留下接口说明。若学生动作定义不同，先按名称对齐物理目标，再用 `a_student=(q_target_teacher−q0_student)/scale_student` 换算。上一动作应来自实际执行目标在教师坐标下的表达。本次不把新教师接进旧蒸馏流程。

## 7. 首轮评测直接回答“能否从站立倒走”

### 7.1 固定指令必须真正送达策略

保留 `play` 的随机指令模式。另提供 `--cmd VX VY WZ` 和 `--case`，以及批量 `eval`。固定模式在所有 Play 默认值应用后关闭 heading、随机重采样、站立/原地转向/低速覆盖和外部推力。关闭 RSI、观测噪声、探索采样及材质/质量随机化。使用默认姿态和同一平地。

- 优先让独立的确定性 command term 在生成第 t 步观测前写入该步指令，控制区间为 `[t,t+dt)`。检查重置第一步及每个换令边缘。上一动作和五帧命令历史按时间前进，每步只追加一次。不要在换令时一次填满全部历史，也不要只改命令张量而不给 actor 最新观测。
- 每步断言计划指令、command manager、Actor 最新指令三维、速度奖励实际读取值一致，记录 mismatch 和首次异常时间。特别防止旧脚本里 `272:275` 的单帧索引混入。指令不一致使该次评测无效，先修复评测器。
- 只读复用 `scripts/instinct_rl/amp_fusion_eval.py` 的 `CASES`、`protocol`、`summarize` 等纯指标逻辑，或以同样输入做数值回归。新建仿真与 actor 适配器。不要导入会启动旧模拟器的 CLI。28 个场景中含超过 10 s 的序列，评测超时设为最长序列另加至少 1 s，关闭随机初始 episode 长度。不要把计划结束的 padding 算成成绩。

### 7.2 先跑六个关键场景，再跑完整协议

| 组别 | 指令与用途 |
|---|---|
| 后退 | 先站 2 s，再分别固定 `(-0.3,0,0)`、`(-0.5,0,0)` 各 6 s，从默认站姿独立起步 |
| 双侧 | 同样先站 2 s，再分别给 `(0,±0.3,0)`、`(0,±0.5,0)` 各 6 s |
| 前进保留 | 重点检查 +0.5、+1.0 m/s，另看 +1.5 m/s，核对步态和跌倒 |
| 完整协议 | 固定四方向速度、站立、双向转身、前进切后退、连续换侧、后退接转身和刹停等，完整沿用 28 场景 |

每个主场景正式筛查 32 个副本，冒烟每场景 2 个即可。并行量可分批，输出 seed、场景名、实际初态和动力学摘要。默认确定性副本可能完全相同，需报告重复性，不能将 32 个相同轨迹解释为 32 份独立泛化证据。需要鲁棒性评估时追加单独标记的多初态测试。不要混进基线。

1. 对后退同时报告机体 yaw 坐标系下的**带符号 vx 均速**、沿指令方向的正向投影速度、以发令瞬间朝向为准的净后退位移、侧向漂移和最大航向偏差。用 `root_link_lin_vel_w` 计算主指标，并保留按旧评测 `root_lin_vel_w` 质心口径生成的对照列，字段名注明参考点。脚滑同样注明链接或质心。姿态、PD、资产、初态或评测量不一致时只做分列描述。
2. 报告首秒位移、起步延迟、未起步率。延迟定义为首次连续 0.30 s 窗口的平均沿令速度达到目标 50% 时的窗口结束时间。稳态统计去掉发令后前 1 s。提前跌倒、失效、意外 timeout 计入失败分母，不能把自动 reset 后的新轨迹算进旧样本。
3. 延用现有初筛标准。单条完整存活、稳态沿令均速达到目标 70%–130%、正交均速绝对值 ≤0.10 m/s。六个关键场景分别以 24/32 为参考。对 −0.3、−0.5 m/s，稳态 vx 的目标区间分别为 [−0.39,−0.21] 和 [−0.65,−0.35]。额外列出转身代偿或净位移方向错误的副本，不能仅凭投影速度宣称直线倒走。
4. 输出 `metrics.json`、场景摘要 CSV、可选分时轨迹及单场景侧视/后视回放命令。保留足滑、双脚同时落地比例、腾空比例、步频、沿令步长、动作变化和跌倒率。若看到之前的同步跳跃，能快速对照接触与速度。每次报告给出确切 checkpoint、命令、控制频率及有效样本数。
5. 上述阈值是策略行为的初筛标准。开发短训只验证链路、数值和日志，不能推断后退已经学会。未经正式训练，不写“已解决后退”。正式训练后若表现欠佳，先检查指令、奖励、专家编码和镜像，再提出下一轮实验，保持本次原版基线不变。

## 8. 开发顺序与交付验收

按以下顺序直接实现，每步修复发现的问题后继续。单卡运行，默认只进入短验收。原始仓库有失败项时保留修改前后的同命令结果，区分原有问题与本次引入的问题。

| 阶段 | 可核查的完成标准 |
|---|---|
| A · 版本和隔离 | 记录依赖与导入路径，原注册快照、原配置与旧测试基线。新包独立注册训练和 Play。新依赖或缓存不存在时旧入口仍能导入 |
| B · 数据与环境 | 两份原始输入哈希、全部锚点、真实帧样例、姿态旋转、非零 yaw、关节双向映射、非零质心偏移、噪声、指令分组、RSI、21 项奖励和终止均有测试 |
| C · 算法 | 真尺寸 CPU 张量完成至少一次完整 PPO + D 更新。检查网络参数变化、梯度有限、D 更新 4 次、RMS 增量、镜像复原、奖励与 timeout 单次计算、replay 覆盖和混合 done 窗口。模拟固定输入对照公式或上游实现，报告最大误差 |
| D · 仿真 | 真实 Isaac Lab 可用时，32 环境 × 20 轮，额外续训 2 轮，验证加载前后及更新后的状态。短训中强制触发局部真实终止和超时，检查命令切换、接触历史和实际关节目标。移除新数据路径后 Play、批量评测、导出与教师比对 |
| E · 原路线回归 | 不装新依赖、不带新变量的进程运行原检查和 CPU 套件。有训练环境时运行两个旧配置检查，在独立临时目录各短跑原 OmniLoco、旧 AMP、Fusion。禁止覆盖旧 checkpoint |
| F · 交接 | 新增使用说明、实测报告、迁移映射、授权来源、已验证与待验证清单、首轮训练和评测命令。检查最终 diff 与改动前快照，原有改动和数据保留原样 |

### 8.1 约定的 CLI

请使以下操作可从仓库根目录调用。这里给出的是**待实现的接口**。若本仓库约定要求改名，保持等价功能，在最终说明中给出实际可复制命令，并用脚本验证命令与解析器一致。新脚本默认使用各自的新任务，也要接受显式新 ID，拒绝误传旧任务。

```bash
# 开发时执行，测试结果放在独立目录
python scripts/check_repo.py
python -B -m unittest discover -s scripts/tests
python scripts/legged_amp/prepare_data.py --md-root data/amp_fusion/motiondecode
python -B -m unittest discover -s scripts/legged_amp/tests
python scripts/legged_amp/check.py --offline

# 已配置好 Isaac Sim 的训练机执行
export PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"
python scripts/check_install.py
python scripts/instinct_rl/check_amp_configs.py --headless
python scripts/instinct_rl/check_amp_fusion_configs.py --headless
python scripts/legged_amp/check.py --headless
bash scripts/legged_amp/smoke.sh
```

`smoke.sh` 用独立输出目录，遇错返回非零，自动找到本次产生的实际 checkpoint 并完成短续训和无数据回放。用 shell 子进程隔离环境变量。不要靠移动、删除、改名用户的真实数据或权重来测试缺失场景。若没有 Isaac Lab、CUDA 或图形界面，仍交付代码、真实数据离线检查、可用 CPU 测试和训练机一键冒烟脚本，逐项写明实际运行条件和阻塞原因。

### 8.2 正式使用示例，仅写进说明，开发阶段不要启动长训

```bash
# 原配 4096 环境。先保存约 10k 轮以内的基线用于评估
python scripts/legged_amp/train.py --headless --num_envs 4096 \
  --max_iterations 10000 --seed 42 --run_name ll_flat_s42

# 传入上一步输出的实际 checkpoint 路径
: "${CKPT:?请先设置本次训练的 CKPT 绝对路径}"
python scripts/legged_amp/play.py --checkpoint "$CKPT" --num_envs 1 --cmd -0.5 0 0
python scripts/legged_amp/play.py --checkpoint "$CKPT" --num_envs 1 --case backward_0.3
python scripts/legged_amp/eval.py --headless --checkpoint "$CKPT" --suite primary --replicas 32
python scripts/legged_amp/eval.py --headless --checkpoint "$CKPT" --suite full --replicas 32
python scripts/legged_amp/export.py --checkpoint "$CKPT"

# 需要续训时明确追加轮数，并创建新运行目录
python scripts/legged_amp/train.py --headless --num_envs 4096 \
  --resume "$CKPT" --additional_iterations 2000 --run_name ll_flat_s42_cont
```

保留原配 50,000 轮上限，上例 10,000 只是首轮观察点。建议保留 2k、5k、10k 的评测结果。4090 显存不足时允许显式切到 2048 或 1024 个环境，记录每轮总样本、累计环境步、峰值显存和每秒样本数。按累计环境步比较，不要把降低并行数后的相同轮数视为相同预算。不要静默缩小网络、删掉对称训练或改动风格权重。

### 8.3 最终回复给仓库所有者

- 列出新增入口、主要改动路径、实际依赖路线、上游与本地差异，明确哪些旧文件发生了变化及原因。
- 给出从准备数据、冒烟、正式训练、指定 checkpoint 续训到纯后退回放、完整评测、导出的实用命令。说明如何在当前机器复现，标出输出路径。
- 每项测试标明通过、失败或未运行，给出关键数字与必要日志。将“迁移实现已完成”“物理仿真已验证”“训练后已测出稳定后退”三种结论分开。
- 明确 PhysX 与上游默认 Newton MJWarp 的数值差异，说明教师未来接 Stage 2 时需要核对的观测历史、关节顺序和动作尺度。交付时保留用户原分支、原有可运行路线与训练产物。

