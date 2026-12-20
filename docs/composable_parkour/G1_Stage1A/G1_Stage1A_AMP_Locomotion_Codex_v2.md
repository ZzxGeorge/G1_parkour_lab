# 给本地 Codex 的任务书 · G1 Stage 1A AMP Locomotion · v2

## 1. 本次交付

请在我本地的 `G1_parkour_lab` 仓库内直接完成实现、验证和训练。你有权在该项目中增加新任务、测试、文档和本地训练产物。先阅读本地代码和项目约定，给出简短执行计划后继续做。无需每步等我确认。

**目标是在单张 RTX 4090 或 L40 上，从头训练一个支持全向速度指令的 G1 AMP 行走教师，后续可直接替换 Stage 2 双教师 DAgger 的行走教师。** 我希望改善原有纯 PPO 行走的步态，同时保留速度跟踪、低速稳定、停走、转向和抗扰动能力。

本轮只完成 Stage 1A。保留原纯 PPO 任务和原有 checkpoint 作为对照。Climb58 上下台将来使用局部 Motion Tracking，登顶恢复和下台前调步将来单独训练。本轮不训练翻越、跌倒起身、过渡组、高程学生或深度学生，不加入 BFM、技能潜变量、额外部署网络或全新的仿真框架。不要改写、清理用户现有工作，不提交或推送远程仓库。

## 仓库组织与基线保护

**在当前仓库、当前工作分支里并行维护两套可独立运行的训练路线。** 以任务 ID 和独立配置选择路线。运行旧命令应继续得到旧行为。保留现有五阶段流程作为可复现的实验基线。新路线本轮只实现 AMP 行走教师。

| 项目 | 原路线 Baseline | 新路线 Composable Parkour |
|---|---|---|
| Stage 1A | `Instinct-Unified-OmniLoco-G1-v0` | `Instinct-Unified-OmniLoco-AMP-G1-v0` |
| 行走实验目录 | `g1_unified_omni_loco` | `g1_unified_omni_loco_amp` |
| 越障部分 | 沿用原 Climb58 整段跟踪和后续流程 | 未来使用局部上下台参考和过渡训练，本次不实施 |
| 文档 | 原 `docs/training_pipeline.md` 保持可用 | 新建 `docs/composable_parkour/stage1a_amp.md` 记录命令和产物 |

### 先留存基线依据

- 检查 `git status --short`、`git branch --show-current`、`git rev-parse HEAD`。在工作报告中记录原分支、完整提交号和已有修改范围。若本地已存在本任务的部分实现，先识别并接续，避免重复注册或覆盖用户改动。
- HEAD 只代表已提交内容。若已存在未提交的基线修改，区分用户修改与本次新增内容。遇到直接冲突，先采用新增文件方式隔离，无法安全处理时再说明冲突。不替用户切换或创建分支、打标签、提交、推送、暂存、stash、reset 或清理工作区。
- 保留历史模型、训练日志、导出文件及对应的 `params/`。不移动、不覆盖，不把本地大文件加入源码。已有权重可用于评测，禁止将新实验写入原运行目录。

### 实现边界

1. 保持共享的 G1 机器人资产、仿真环境基类、PPO、归一化和训练入口。用新文件定义派生配置、动作数据加载和 AMP 任务逻辑。无需复制整份项目或创建第二套训练框架。
2. 优先在现有 `tasks/locomotion/config/g1/` 及其 `agents/` 下分别新增 AMP 配置文件。任务注册与算法导出只做必要的增量修改。旧任务配置不得被原地修改，尤其注意共享可变配置和模块导入副作用。
3. AMP 数据和可选依赖按需加载。即使没有设置 AMP 数据路径，原有任务也必须可以注册、训练、回放和导出。保留 `train.sh`、`play.sh` 的原有调用方式。避免在所有阶段加入全局路线开关。
4. 仅在明确选择新任务时使用新的实验目录和日志。原 Stage 2 默认教师路径和加载行为保持不变。验证新教师时只在该条命令的作用域内显式传入新 checkpoint，不能改写用户的长期环境变量或取跨目录的最新权重。
5. 如确实要修改共享实现，说明必要性、受影响的旧调用及回归测试结果。若修改可能影响旧行为且无法验证，优先将差异收回到新派生类中。

### 双路线验收

- 修改前后对照原 OmniLoco 的生效配置，检查任务注册、观测项顺序、动作映射、奖励、终止、指令分布、算法类和实验目录。原纯 PPO 不应加载判别器或依赖 AMP 动作文件。
- 新旧任务能够在同一环境内分别构建，且先构建 AMP 再构建原任务也不污染原配置。运行适用的已有测试，检查旧 Stage 2 至 5 的注册与配置。无需为验收重跑整套五阶段训练。
- 在资源允许时用独立测试目录验证旧任务的短回归，使用已有旧权重时只读。报告哪些验证属于静态检查、哪些实际跑过。检查最终新增和修改文件清单，包括未跟踪文件。将基线保护作为正式训练前的验收项。

## 2. 先确认本地接口

以本地当前代码为准。以下定位依据公开仓库 `da29622`，无需切换分支或回退版本。以下路径均相对于本地仓库根目录。

| 查阅入口 | 核对内容 |
|---|---|
| `README.md`、`docs/training_pipeline.md`、`docs/assets.md` | 当前训练、动作数据和 Stage 2 接口 |
| `source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_env_cfg.py` | 环境契约、关节顺序、重置与命令 |
| 同目录 `flat_env_cfg.py`、`agents/omni_loco_ppo_cfg.py`、`agents/instinct_rl_ppo_cfg.py`、`__init__.py` | 继承的奖励、训练配置、任务注册 |
| `source/instinct_rl/instinct_rl/algorithms/wasabi.py`、`ppo.py` | 已有 WasabiPPO、AMP 损失、辅助奖励和 checkpoint |
| `source/instinct_rl/instinct_rl/modules/discriminator.py`、`storage/amp_storage.py`、`runners/on_policy_runner.py` | 判别器、状态对、归一化前的处理、训练和存档 |
| `scripts/tools/convert_parkour_motions.py`、`scripts/instinct_rl/eval_loco_teacher.py` | 动作格式和已有行走评测 |
| `source/instinct_rl/instinct_rl/algorithms/heterogeneous_dagger.py` | 真实 Stage 2 TeacherAdapter 读取契约 |

先检查 `git status`、Python/Isaac Lab 环境、可用 GPU、显存及已有训练进程。复用现有环境。若当前是 Windows 编辑端，确认仓库配套的 WSL、Linux 或现有训练入口，不擅自重装 Isaac Sim、驱动或覆盖用户环境。

### 新任务名称

- 训练 ID 建议用 `Instinct-Unified-OmniLoco-AMP-G1-v0`。
- Play ID 建议用 `Instinct-Unified-OmniLoco-AMP-G1-Play-v0`。
- 实验目录独立使用 `g1_unified_omni_loco_amp`。原 `Instinct-Unified-OmniLoco-G1-v0` 的行为保持不变。
- 优先继承原 OmniLoco 环境、策略网络和 runner 配置，只添加训练所需的 AMP 数据流、算法配置和必要扩展。不要直接把原任务的算法名改掉。

### 必须保留的教师接口

- Actor 输入 623 维，顺序为 `height_scan(527), velocity_command(3), projected_gravity(3), base_ang_vel(3), joint_pos_rel(29), joint_vel(29), last_action(29)`。平地也保留高程输入。
- 保留 29 维关节动作、`OMNI_LOCO_JOINT_ORDER`、默认姿态偏置、动作 scale 1.0、原执行器、原动作裁剪行为和观测归一化。仿真步长 0.005 s，decimation 4，控制频率 50 Hz。
- 初版沿用现有指令范围。前后速度 −0.5 至 1.0 m/s，侧向速度 −0.5 至 0.5 m/s，偏航角速度 −1.5 至 1.5 rad/s。保留 15% 站立指令、原 10 s 重采样作为第一版对照。另用评测脚本测试快速切换，不通过删除契约检查来改变配置。
- AMP 仅在训练中提供奖励。部署 Actor 不读取参考动作、判别器、真实速度标签、未来命令或技能编号。先保留原 actor/critic 网络规模与 PPO 超参数。

## 3. 动作数据与预处理

1. 优先查找项目已有的 G1 行走数据以及我指定过的本地 `WalkandRun` 路径。核对真实数据字段、频率、四元数顺序、关节名称、坐标系和单位。不要把 Climb58、Vault、起身片段或任意包含 NPZ 的目录默认当成行走库。
2. 若没有合适的全向数据，使用项目 `docs/assets.md` 指向的 PHP 官方 `motions-locomotion` 数据作为可跑通的第一版。只下载这个数据包，遵循上游许可和校验步骤，使用可配置的本地数据目录，不提交原始数据。若已有缓存先校验并复用。
3. [官方发布页](https://github.com/amazon-far/php_parkour/releases/tag/training-motion-examples-v1) · [行走数据下载](https://github.com/amazon-far/php_parkour/releases/download/training-motion-examples-v1/php-motions-locomotion-v1.tar.gz) · [上游校验清单](https://github.com/amazon-far/php_parkour/blob/main/release-assets.json)。v1 压缩包 SHA-256 为 `2397220209b5ce32cd886340f5b12f62821f17e40bff0d2958b1a70295a08dcf`。该版包含 100 条 50 Hz 轨迹、71,042 帧。仅在片段内构成相邻帧对，过滤前应得到 70,942 对。
4. PHP 的 `*_motion.npz` 中 `joint_pos` 有 36 列，前 7 列是基座位置和四元数，后 29 列为关节。项目的 `*_retargeted.npz` 则可包含独立的 `base_pos_w`、`base_quat_w`、`joint_pos` 和 `framerate`。按实际格式适配。**必须按名称重排到 Isaac 的关节顺序**，检查重名、缺失、非有限值和异常跳变。不同频率分别重采样至 50 Hz，旋转插值处理四元数符号连续性。
5. 输出数据审计表，统计总时长、静止、前进、后退、侧移、转向、跑步以及各速度区间覆盖。PHP 数据以站立、向前行走、转弯和跑步为主，后退非常少。不能将转弯中的横向速度直接当成独立侧移，也不要用时间反放伪造后退。根据指令覆盖分层采样。对明显缺少参考的指令区间，先保留速度任务并减弱或关闭对应 AMP 约束，记录处理方式。不要缩窄原策略的指令范围来提高分数。

## 4. AMP 接入

### 训练数据流

优先复用 `WasabiPPO` 的判别器、优化器与保存逻辑。若现成接口不满足需求，新增最小的派生算法与独立配置。检查 runner 的算法解析和注册机制，不依赖未经验证的动态导入。无需重写 PPO。

- 从真机可部署 Actor 之外的无噪声模拟状态构造判别器输入。建议第一版每帧使用基座坐标系线速度 3、角速度 3、投影重力 3、关节位置 29、关节速度 29，共 67 维。两帧拼接 134 维。若复用未归一化的 critic 观测，确认关节位置是否减了默认姿态，并让专家数据做完全相同的处理。
- 策略和参考必须使用同一个特征定义、时间间隔、速度坐标系和归一化。命令、高程图、动作输出、环境编号及世界系绝对位置不进入判别器。验证特征来自归一化之前，避免 D 仅凭数据处理差异分类。
- 参考对不能跨动作片段。策略对不能跨 reset、done、timeout。检查向量环境是否自动重置。拿不到真实末状态时，将该步风格奖励置零并从判别器采样中排除，保留 PPO 的原任务终止惩罚和超时处理。全无效 minibatch 应安全跳过。
- 优先采用一次预处理、批量采样，避免每个控制步读磁盘或逐环境循环。单卡先用小型 MLP 判别器，例如隐藏层 [256, 128]、ELU。判别器状态、优化器、必要归一化统计均支持保存与恢复。
- 若使用 `prepare_observation_pack`，检查 runner 的初始观测和后续观测路径。不要把 AMP 特征拼入 623 维策略观测。若基类训练存储不自动过滤无效状态对，在新任务的算法或存储子类中显式处理。

### 奖励与调参

保留原 PPO 的速度跟踪、稳定、姿态、滑步、动作变化率、关节保护和扰动训练。先独立记录各项奖励。初版可使用仓库已有的 `BCEWithLogitsLoss` 与 `log` 风格奖励配对。用数值稳定形式计算。

$$
r_t = r_t^{\mathrm{task}} + w_{\mathrm{amp}}\,m_t\,r_t^{\mathrm{style}}
$$

其中 m_t 为有效性和数据覆盖权重。检查环境奖励是否已积分了 dt，核对 `PPO.process_env_step` 的辅助奖励路径，避免重复加奖励或重复乘 dt。若原奖励已按 0.02 s 积分而辅助奖励直接按步加入，可先用 0.002 作为单步 AMP 系数试跑，依据实际贡献调节。把系数暴露在配置中，设为 0 时应能复现原任务奖励。

如果已有手臂、腰部默认姿态惩罚明显阻碍自然摆臂，先用日志和回放确认，再在 AMP 派生配置中单独消融。避免同时大改 PPO、奖励、命令和网络。

## 5. 验证和训练顺序

### A. 离线与小批量验证

- 新增可重复的测试，覆盖关节重排、参考片段边界、50 Hz 采样、左右顺序、同一状态经专家和机器人特征路径的一致性、reset 过滤、零系数退化、风格奖励只加一次。
- 运行已有相关 CPU 测试。用真实行走片段执行至少一次判别器更新，确认损失与梯度有限、判别器参数变化。检查 PPO 反向传播不误入判别器。
- 若 GPU 环境可用，从仓库根目录执行以下冒烟训练。若本地 CLI 有差异，自行适配并记录最终命令。

```bash
python scripts/check_install.py
bash train.sh --task Instinct-Unified-OmniLoco-AMP-G1-v0 \
  --headless --num_envs 32 --max_iterations 20
```

验证优化、存档和恢复训练。用真实 checkpoint 检查原评估或 Play 路径及 Stage 2 行走 TeacherAdapter，重点验证 623→29、归一化与动作均值一致。无需启动完整 Stage 2。保留 `model_*.pt` 和同目录 `params/agent.yaml`、`params/env.yaml`。

### B. 单卡正式训练

若本地已有可用的空闲 GPU、数据检查通过、冒烟训练无误，直接启动一项正式训练。遵循现有机器的调度方式，避免抢占其他任务或结束已有进程。只用一张卡。按原训练指南以 4096 个环境、20500 轮作为起始预算，若显存不足优先下调并行环境。不要并行重训原 PPO 基线。

```bash
bash train.sh --task Instinct-Unified-OmniLoco-AMP-G1-v0 \
  --headless --num_envs 4096 --max_iterations 20500
```

保证上面的命令能找到已配置的动作路径，若依赖额外环境变量，在文档里给出完整命令。长训练使用本机已有的可靠持久会话或作业调度工具，保留日志，确认至少完成若干次更新，报告进程或作业号、日志、权重目录、显存与速度。若训练仍在运行，明确标记进度。不要把 20 轮冒烟测试当成可用教师。

### C. 评估与后续接口

记录任务回报、原始及加权 AMP 回报、有效样本比例、判别器损失和两类样本的输出、速度跟踪误差、摔倒率、足部滑移和动作变化率。评测用相同初态、指令序列和扰动种子，尽可能与已有 PPO checkpoint 对比。

重点检查零指令站稳、前进、后退、左右侧移、原地转向、行走中停车、停后再走、左右 90° 转向、突然减速和受推恢复。分别报告不同指令的表现，特别留意动作更自然但刹停距离变长、侧移被抑制或零指令原地踏步。

为后续 Climb58 准备好教师和可选数据采集入口，说明如何从该策略采集策略实际执行时的行走状态，覆盖左支撑、右支撑及双支撑。后续只有在正常行走的可靠状态上才使用行走教师监督。不要在本轮加入上台恢复、下台调步或跨台接触阶段的强制行走模仿。

## 6. 交付给我

请用中文简要汇报以下内容。

1. 基线分支与提交号、改动文件清单、共享修改的必要性、新旧两条路线的启动方式和回归验证结果。
2. 实际使用的动作数据、指令覆盖缺口、最终 AMP 特征与奖励权重。
3. 已执行的测试、具体结果和未验证项。若受阻，写明准确原因并完成其余能做的工作。
4. 可复制的训练、续训、回放、评估命令，运行目录、进程和当前进度。给出有实际评测依据的推荐 checkpoint，若还没有就明确说明。
5. 如何将新权重通过 `STAGE2_LOCO_CHECKPOINT` 交给后续 DAgger。停在 Stage 1A，等我确认下一阶段研究方案。
