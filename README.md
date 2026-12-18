# G1_parkour_lab

让宇树 G1 29DoF 用**同一套策略**完成平地行走、接近箱体、上箱、下箱和恢复行走。训练基于 Isaac Lab，当前主线使用 Climb58 的 `clip_02`。部署时，策略只读取速度指令、本体状态和深度图，以 50 Hz 输出 29 维关节动作，无需输入技能编号、参考轨迹或箱体位置。

[快速开始](#快速开始) · [五阶段训练命令](docs/training_pipeline.md) · [奖励与重置](docs/masked_transition.md) · [动作保持损失](docs/action_keep.md) · [深度相机](docs/d435i_camera.md) · [数据来源](docs/assets.md)

## 五阶段训练流程

两次蒸馏解决不同的问题。第一次把两个教师的技能合到一个策略里，第二次把感知输入从仿真高程图换成机载深度图。每次蒸馏后都用 PPO 训练完整的越障过程。

```mermaid
flowchart TD
    A["1A · OmniLoco 行走教师"] --> C["2 · 双教师 DAgger<br/>高程图学生 Hist5"]
    B["1B · Climb58 翻越跟踪教师"] --> C
    C -->|初始化 actor| D["3 · 高程图统一 PPO"]
    D -->|提供动作标签| E["4 · 深度图 DAgger 学生"]
    E -->|初始化 CNN 和 actor| F["5 · 深度图统一 PPO"]
    E --> G["冻结深度学生副本"]
    G -.->|仅翻越时提供参考动作| F
    F --> H["导出深度编码器、归一化统计和 actor"]
```

| 阶段 | 训练方法 | 输出与用途 |
| --- | --- | --- |
| 1 · 专项教师 | OmniLoco 跟踪速度指令。Climb58 使用高程扫描和 NPZ 参考动作训练全身跟踪。两位教师分别训练。 | 行走教师和翻越教师的观测分别为 623 维和 448 维，输出采用同一套 29 维动作定义。 |
| 2 · 高程图 DAgger | 两类环境各占一半。按环境选择教师，对每位教师的有效样本分别计算动作均方误差，再等权合并。 | 一个学生从 5 帧高程图、指令和本体观测中学习两项技能，输入共 3115 维。 |
| 3 · 高程图 PPO | 迁移阶段 2 的 actor 和归一化统计，在同一回合中练习接近、翻越和离开。 | 学习何时开始翻越、何时恢复行走。得到阶段 4 唯一的高程图教师。 |
| 4 · 深度图 DAgger | 冻结阶段 3 教师。教师读取高程图，学生用 CNN 编码深度图，模仿教师在相同环境状态下的动作。 | 深度学生使用 **96 维当前指令与本体观测 + 4 × 32 × 48 深度图 = 6240 维**。NoHist 指本体只取当前帧，仍保留四帧深度历史。 |
| 5 · 深度图 PPO | 加载阶段 4 的 CNN、actor 和归一化统计，新建 critic。先冻结 CNN 和 actor，预热 critic 500 轮，再以自适应学习率优化 PPO，加入翻越动作保持损失。 | 在深度观测下继续优化完整越障。导出时只保留推理所需的网络与归一化统计。 |

两次 DAgger 默认都在前 2000 轮将执行教师动作的概率从 1 线性降到 0。即使学生接管了动作，教师仍会在学生实际到达的有效状态上提供监督。

### 已导出模型的训练记录

下表根据本地导出包中保存的 `params/agent.yaml` 和 `params/env.yaml` 整理。训练指南中的示例轮数可以调整。

| 导出节点 | 上游权重与配置 |
| --- | --- |
| 深度 DAgger · 7000 轮 | 高程图 Hist5 PPO 的 `model_13000.pt` 提供动作标签。 |
| 深度 PPO · 28000 轮 | 从深度 DAgger 的 `model_7000.pt` 初始化，翻越前后段的动作保持权重均为 1。 |
| 深度 PPO · 30000 轮 | 从深度 PPO 的 `model_28000.pt` 续训，保存的配置中启用了增强深度域随机化。 |

**阶段 3 至 5 默认分配 50% Loco、50% Transition**，与上表三个深度模型的保存配置一致。例如 4096 个环境中，2048 个练习行走，另 2048 个练习连续越障。Transition 内也有箱前和箱后行走，所以实际处在翻越动作中的样本通常少于一半。可用 `--loco_env_fraction` 覆盖[环境分组默认值](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_ppo_cfg.py)。

## 候选创新点与验证方法

### 1. 只在翻越时约束 PPO 与深度 DAgger 的动作差异

**机器人即使能翻过箱子，下箱姿态也可能明显偏离示范。** 同时，深度 DAgger 的平地行走仍有改进空间。阶段 5 从同一个深度学生初始化两份策略。一份继续用 PPO 训练，另一份冻结下来，只在翻越阶段提供参考动作。

当机器人站上箱顶、准备下箱时，PPO 和冻结的深度 DAgger 副本读取同一份带噪深度历史和本体观测。即使机器人已经偏离 NPZ 的预定位置，参考策略仍根据机器人**此刻的观测**给出动作。训练时比较两个策略在采样探索噪声前的动作均值。

```math
\mathcal{L}=\mathcal{L}_{\mathrm{PPO}}+
\frac{\lambda}{29\,|B|}\sum_{i\in B}
m_i\left[(1-b_i)+\rho b_i\right]\,
\left\|\mu_\theta(o_i)-\mu_{\mathrm{DAgger}}(o_i)\right\|_2^2
```

- `B` 是整个 minibatch。`m` 在翻越时为 1，在纯行走、箱前接近和箱后离开时为 0。损失对 29 个动作维度和整个批次取平均，因此翻越样本占比也影响约束强度。只有当前 actor 和 CNN 接收这项损失的梯度。
- `b` 是后段权重，以完整动作进度 80% 为中心，在 0.2 秒内从 0 平滑过渡到 1。`λ` 控制总强度，`ρ` 控制后段相对强度。当前任务 **λ = ρ = 1**，所以整个翻越段等权，80% 分界用于分段统计。
- **NPZ 跟踪奖励**比较机器人实际姿态、根节点和速度与示范的差异。**动作保持损失**比较同一观测下两个策略的控制输出，直接加入优化目标，不计入环境奖励或 critic 回报。两者可以同时生效。

这个约束也可能保留 DAgger 下箱过快的习惯。行走样本的直接约束为零，但行走和翻越共享网络，仍需同时评估两种技能。详见[算法实现](source/instinct_rl/instinct_rl/algorithms/action_keep_ppo.py)、[任务参数](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_masked_transition_depth_ppo_cfg.py)和[续训规则](docs/action_keep.md)。

### 2. 用箱体相对距离切换奖励，进入翻越后才启动参考时钟

机器人每次走到箱前所需的时间不同。阶段 3 和 5 按骨盆到箱体前侧面的有符号距离切换 `loco → climb → loco`。[两个边界均由示范计算](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_motion.py)，训练时使用同一套箱体坐标变换对齐参考姿态和目标。

| Clip 02 的位置 | 到箱体前侧的距离 | 生效的训练信号 |
| --- | ---: | --- |
| 箱前接近 | 小于 −0.988 m | 行走奖励。参考停在进度 12%，跳过开头的静止段。 |
| 进入翻越 | 首次达到 −0.988 m | 从 0.726 秒开始按控制时间推进 NPZ，启用跟踪奖励。阶段 5 同时启用动作保持。 |
| 离开箱体 | 首次达到 +1.226 m | 到达 NPZ 末帧对应的空间边界，切回行走奖励并停止动作保持。 |

切换单向推进，短暂后退不会反复触发。Transition 全程固定指令 `[1, 0, 0]`，目标位于末帧位置前方 2 m。重置时按 40% 接近、40% 翻越中段、20% 离开采样。从中段重置时，参考时钟从采样到的示范时刻继续。这样可单独练习下箱与恢复行走。详见[掩码和参考时钟实现](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_utils.py)。

### 3. 在双教师蒸馏中筛选有效示范，并按技能平衡损失

阶段 2 的两位教师使用不同的观测。学生偏离示范太远时，翻越教师可能已经超出训练时的跟踪范围。[有效样本判定](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/perceptive_vault_vae_distill_cfg.py)检查根节点、双腕和双踝相对参考的位置偏差，超出阈值的翻越样本不参与模仿损失。

这样筛选后，两个教师的有效样本数可能不同。[蒸馏算法](source/instinct_rl/instinct_rl/algorithms/heterogeneous_dagger.py)先在每条教师路线内算加权平均，再合并有有效样本的路线。例如一个批次有 100 个有效行走样本、20 个有效翻越样本，当前配置仍让两位教师各占一半损失权重。这使翻越监督的权重不会仅因有效样本较少而下降。

### 4. 在异步深度采集下保持两份策略的观测一致

相机按 30 Hz 采集，控制器以 50 Hz 读取[最新已送达的帧](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/depth_timing.py)。同一帧可能跨越多个控制步。[深度处理代码](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/unified_depth_dagger_cfg.py)只在新图像到达时施加一次扰动，再经过延迟队列和历史缓存，最终由 PPO 与冻结参考共享。这避免了两份策略因看见不同的随机噪声而产生额外动作误差。

阶段 5 还模拟距离相关噪声、边缘缺失、成片空洞、模糊和异常帧。时序与噪声强度是[仿真假设](docs/d435i_camera.md)，实机效果仍需独立验证。

### 与相关工作的关系

[Light-Loco-Parkour，第 V-C、VI 节](https://arxiv.org/html/2608.02653v1)已经结合了多教师蒸馏、过渡训练和深度迁移，并在过渡组按阶段切换 AMP 先验。[PreCi](https://arxiv.org/abs/2504.09833)也讨论了在特定状态下约束策略接近参考控制器的动作。本项目主线不使用 AMP。最值得验证的组合是**由同一个翻越掩码控制 NPZ 跟踪奖励和冻结深度学生的动作保持损失**，把约束限定在需要保留示范风格的区间。以上是候选贡献，尚需消融实验确定效果。

### 优先做的消融实验

从同一个阶段 4 checkpoint **分别新开训练**，固定环境比例、critic 预热轮数、深度扰动、训练步数和评测初始状态，使用多组相同的随机种子。将下列参数追加到[阶段 5 训练命令](docs/training_pipeline.md)。

| 实验 | 追加参数 | 要回答的问题 |
| --- | --- | --- |
| A · 仅 PPO 和原有奖励 | `agent.algorithm.action_keep_coef=0.0` | 保留 NPZ 跟踪奖励时，动作还会偏离多少？ |
| B · 约束翻越前段 | `agent.algorithm.action_keep_coef=1.0 agent.algorithm.action_keep_late_weight=0.0` | 让 PPO 自由探索下箱，能否兼顾上箱姿态和落地稳定性？ |
| C · 约束整个翻越段 | `agent.algorithm.action_keep_coef=1.0 agent.algorithm.action_keep_late_weight=1.0` | 相比 B，后段约束能否改善下箱姿态，又不降低完整越障成功率？ |

重点比较**从箱前起步的完整成功率**（`Masked/front_goal_rate`）、翻越后段的关节 RMSE 与根节点位置误差（`ActionKeep/late_joint_rmse_rad`、`ActionKeep/late_root_error_m`），以及纯行走失败率（`Masked/loco_failure_rate`）。同时报告后段样本占比，避免把未进入后段的零误差当作跟踪改善。评估落地恢复时，可额外统计退出 climb 后 1 秒内的速度误差和跌倒率。

这三组能检验动作保持及后段约束的作用。若要验证**为什么只约束翻越**，还需增加一组对行走和翻越都施加约束的实验，与 C 组比较零指令站稳、速度跟踪和越障成功率。这一组需要改动训练掩码，现有系数无法直接开启。

## 快速开始

在项目根目录运行离线检查，仅需 Python 3.11 标准库。

```bash
python scripts/check_repo.py
```

在已按[安装指南](docs/setup.md)准备好的 Linux GPU 环境中，先验证第一位教师能否完成一次短训练。

```bash
python scripts/check_install.py
bash train.sh --task Instinct-Unified-OmniLoco-G1-v0 --headless --num_envs 32 --max_iterations 20
```

完整训练请按[五阶段训练指南](docs/training_pipeline.md)依次选择权重。跨阶段保留 `model_*.pt` 和同次运行的 `params/`。最终的 Play、续训与 ONNX 导出命令也在指南中。

## 目录与开发入口

| 位置 | 用途 |
| --- | --- |
| [train.sh](train.sh) · [play.sh](play.sh) | 加载仓库内两个 Python 包，转发训练、回放和导出参数 |
| [scripts/instinct_rl](scripts/instinct_rl) | 命令行参数、Isaac Sim 启动和 checkpoint 选择 |
| [source/instinctlab](source/instinctlab) | 机器人资产、传感器、Gym 环境、奖励、重置与任务参数 |
| [source/instinct_rl](source/instinct_rl) | DAgger、PPO、编码器、归一化、训练循环与模型迁移 |
| [scripts/tools](scripts/tools) | 转换动作、计算切换距离、检查箱体和读取 D435i 标定 |
| [scripts/tests](scripts/tests) | 无需 Isaac Sim 的 CPU 测试 |
| [docs](docs) | 训练流程、算法、数据和[参考箱碰撞排查](docs/climb58_play_collision/README.md) |

扩展任务时，从[各阶段配置索引](docs/training_pipeline.md#开发入口)找到最接近的环境和 runner，派生配置并注册新的训练与回放 ID。已有的单帧高程图、深度 Hist5、Vault 和早期统一 PPO 变体保留用于对照及兼容旧 checkpoint。

仓库包含主线需要的 G1 资产和动作文件。完整 `php_parkour/` 数据库、训练日志、模型权重、导出包和设备标定留在本地。上游代码、资产归属和可选数据恢复方法见[数据与来源说明](docs/assets.md)。
