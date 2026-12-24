# G1 Composable Parkour · Stage 3 联合训练开发记录

基线为 `f7387ec` 的 [Stage 3A v1](Stage3A_Development.md)。本次按[联合训练任务书](G1_Stage3_Joint_EREM_Codex.md)合入行走保护和边缘相对入口匹配（EREM）。新任务直接从 Stage 2 初始化。训练一个学生，关闭 EREM 就得到 V2 对照组。本文记录实现和 CPU 验证结果，尚无训练效果数据。

## 1. 服务器命令

在已激活 Isaac Lab 环境的仓库根目录运行。阶段 2 请选择 Composable 995D 学生的具体文件。首训还需要已完成转向微调的 Fusion 权重、仓库内的 Fusion 双动作库及 Climb58 参考缓存所需数据。

### 首训

```bash
TASK=Instinct-Composable-Transition-Joint-PPO-995D-G1-v0
read -r -p 'Stage 2 学生 model_N.pt 的路径 > ' STUDENT
export STAGE3A_FUSION_CHECKPOINT="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp_fusion/20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --init_checkpoint "$STUDENT" --max_iterations 3000
```

输出目录为 `logs/instinct_rl/g1_composable_transition_joint_ppo_995d/` 下的独立时间戳目录。每 250 轮存档，首轮预算包含 300 轮预热。单卡显存紧张时可先降至 1024 个环境，各消融组同步调整以保持交互预算相同。

### 追加 1000 轮

```bash
TASK=Instinct-Composable-Transition-Joint-PPO-995D-G1-v0
read -r -p 'Stage 3 联合任务 checkpoint 绝对路径 > ' MODEL
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$MODEL")" \
  --checkpoint "$(basename "$MODEL")" --max_iterations 1000
```

建议从周期 `model_N.pt` 接着训练。`stage3_joint_version=1` 与原 `stage3a_version=1` 单独校验。创建场景前读取存档中的分组、行走奖励表、课程设置、EREM、步态阈值及算法开关。加载当前 Actor/Critic、policy/critic RMS、探索参数、PPO 和判别器优化器、判别器及其统计量、原始冻结锚点及其 RMS、预热进度、独立课程窗口和选模数据。无需再指向原始两份权重。启用 AMP 时仍需与原存档指纹相同的动作库。新物理场景重建回合、历史和负样本池。

### 单因素消融

各组都从同一份 Stage 2 学生重新启动，使用相同种子、环境数和预算。保留首训段设置的变量。V2 对照可直接运行

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --init_checkpoint "$STUDENT" --max_iterations 3000 env.erem.enabled=false
```

其他对照将上行末尾的 `env.erem.enabled=false` 替换为表中一项。续训优先恢复原实验开关。

| 追加的 Hydra 参数 | 默认值 | 对照含义 |
|---|---|---|
| `env.erem.enabled=false` | true | V2，保留 AMP、行走奖励、分段监督、分组优化和 v1 软匹配 |
| `env.erem.prep_guidance_enabled=false` | true | 保留估计，自然与近场首次锁定推迟至 CORE，REF 也只从 CORE 计分 |
| `env.erem.history_steps=1` | 5 | 只用当拍做匹配 |
| `env.erem.track_rate=0.0` | 0.30 | 保留匹配与时钟诊断，跟踪回报为零 |
| `env.entry_match_enabled=false` | true | 仅去掉旧 PREPARE 匹配增益 |
| `agent.algorithm.loco_amp_enabled=false` | true | 关闭风格项及 D 更新，跳过动作库 |
| `env.fusion_loco_rewards_enabled=false` | true | 使用 v1 连续控制项，保留 Joint 的异常承重跟速限制和受控下台奖励判定，EREM 与 AMP 独立 |
| `agent.algorithm.walk_teacher=stage2` 或 `'agent.algorithm.walk_teacher="off"'` | fusion | 换成冻结学生或关闭行走动作监督 |
| `agent.algorithm.walk_bc_coef=0.0` | 1.0 | 仅关闭行走动作损失 |
| `agent.algorithm.skill_keep_coef=0.0` | 0.25 | 仅关闭可信 REF 动作损失 |
| `agent.algorithm.group_adv_norm=false` | true | 改用 v1 全局优势标准化 |
| `'env.group_fractions=[0.20,0.35,0.45]'` | 0.35 / 0.30 / 0.35 | 改回 v1 外层比例 |

### MuJoCo 回放与对照

```bash
read -r -p '回放用的模型文件或运行目录 > ' MODEL
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn ground --speed 0.8
# 单独测试下台时从台面中央开始
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn platform --speed 0.8
```

不传 `--checkpoint` 可从 Stage 2、3A v1、Stage 3 联合任务三个目录中选择。指定运行目录会取最新的 `model_N.pt`，查看选模结果请显式指定 `best_balanced.pt` 或 `best_natural.pt`。回放仅加载当前学生和 policy RMS。G / T 切换到地面 / 台面并复位，R 按当前起点复位，WASD 平移，QE 转向，空格停步，P 暂停，L 显示或隐藏速度上限窗口。`--speed` 设置初始平移速度上限。

对比 Stage 2、v1 第 2750 轮和联合训练的周期权重。先从 G 转身远离箱体，在开阔地面依次测前进 0.8、后退 0.5、左右侧移 0.4 m/s 和左右纯转 1.0 rad/s。再从 G 测自然接近、上台后续走、停步和转向，从 T 测正面或侧面下台和落地续走。使用相同起点、限速和指令，不在过渡中切换控制器。

## 2. 训练结构与阶段门控

- 复用固定 3 × 3 m、约 0.585843 m 高平台。上台与下台独立训练，实际阶段、命令、物理成败及课程仍由 v1 `TransitionState` 负责。EREM 仅产生训练侧的诊断和奖励。无在线 Mirror 教师。
- 学生使用真实扫描 527、当前指令 3、按项排列的 5 帧历史 465。Actor 为 995 → 256 → 128 → 128 → 29、ELU，50 Hz，目标为默认关节角加动作。特权 Critic 不变。训练辅助组 `joint_state` 单独传递 35 维干净 AMP 状态、传感器相对支撑面高度、AMP 门控、复位编号和前进系数，不进入学生或 Critic。
- 迁移 Stage 2 Actor 和冻结的 policy RMS，另存冻结学生。重建 Critic、优化器和标准差。前 300 轮以 1e−4 只优化 Critic，按 std 0.10 正常采样，按完整回报估值。Actor、std、D 和 D 的 RMS 保持冻结，课程窗口暂停。第 301 轮起联合训练。PPO 固定 3e−5，24 步，3 epochs × 4 minibatches，clip 0.15，γ 0.99，λ 0.95，熵系数 0.0005，std 下限 0.03。
- 每 20 个环境交错分配 LOCO / UP / DOWN 各 7 / 6 / 7。LOCO 内部平地、台面内部、临边保持 50/25/25。上下台 NATURAL / NEAR / REF 依次为 50/25/25、70/15/15、85/5/10。各方向独立按 256 个自然完整回合的 40% 和 65% 成功率晋级。GAE 后以 `returns - values` 在三个组各自的时间和环境维上做总体标准化，零方差组置零，不改 returns。
- 动作前按同一状态生成两个互斥标签。Fusion 使用 272 维 `clip(torso_z - z_support - 0.5, -1, 1)` 和 96 维当前指令及最新本体与实发动作。Stage 2 使用原 995 维观测。各自 RMS 各用一次，确定性均值供标，无梯度，不接管。损失为 `L_PPO + 1.0 L_walk + 0.25 L_ref`，先在 29 维上平均平方误差，各列分别除以有效样本数，空列为零。原合并动作损失不再叠加。
- 动作后在自动复位前只调用一次阶段推进，使用同一组几何和受力计算 EREM、行走率和物理事件。支撑面用世界原点高度加实际所处层的高度，按真实足部承重切换，腾空时保留上一层。UP、DOWN 在跨层混合或手膝承重时继续豁免 Fusion 行走项。AMP、EREM 和学生各自维护历史，常规换令和 rollout 分界不清历史。

| 阶段 | 行走强度 g 与风格 | 动作监督 | 运动跟踪 |
|---|---|---|---|
| LOCO 正常步行、技能正常接近 | 1，技能接近的正收益受有效前进限制 | 可靠普通行走用 Fusion，临边调整关闭 | 关闭 |
| LOCO 异常手膝承重或跨层混合支撑 | 物理项 g 保持 1，平移及偏航跟踪收益为 0，AMP 断窗 | 关闭 | 关闭 |
| PREPARE | 上台 1.10 m、下台 0.85 m 入区，距离比与 0.4 s 线性衰减取历史最小值 | 关闭 | 仅已锁定且满足晚期事件时弱跟踪 |
| CORE | 0 | 仅原可信 REF 使用冻结学生 | 锁定后正常跟踪，首足到达后按条件渐退 |
| RECOVER、FOLLOW | 恢复起 0.4 s 渐增，前 0.2 s 断 AMP 窗 | 恢复正常行走后再启用 Fusion，上台避开四周 0.55 m 边缘区 | 真实恢复当拍归零 |

可靠步态要求投影重力 z 小于 −0.85，无手膝承重、混合支撑和终止。可信 REF 沿用 v1 的独立参考时钟和跟踪门控，准备期与恢复后关闭。NATURAL、NEAR 即使成功锁定也不会转成 REF。

## 3. 回报和判别器

```text
r_base       = R_edge + dt [(1-g) C_v1 + 0.70 g C_fusion]
r_ref        = dt × 0.30 × w_ref × score
r_task_joint = r_base + r_ref
r_style      = 0.30 × dt × 4 × g_amp × max(0, 1 - 0.25 (D - 1)²)
r_final      = r_task_joint + r_style
```

`dt = 0.02 s`。环境端以 `r_task_joint / dt` 交给 RewardManager，算法端仅加一次风格项，然后执行一次超时 bootstrap。行为克隆只参与优化损失。

**纯 LOCO 的门控。** 平地、台面内部和临边三组均保留 Fusion 物理项。手膝承重用 `~s.unloaded` 和腕、膝台面接触共同识别，平地无需台面接触标志。异常时单独关闭平移及偏航跟踪收益、AMP 和行走教师监督，异常接触、躯干与骨盆姿态、足滑、关节越限等惩罚照常结算。单脚支撑及正常摆腿不会单独触发此限制。显式关闭 Fusion 物理项做消融时，异常行的 v1 平移及偏航跟踪收益也为零。

**Joint 下台事件。** 保留 v1 的物理事件及判据，仅过滤送入奖励的单次事件。首次越边要求已见台面支撑、越边时有有效摆脚或台面支撑、法向速度 ≤1.65 m/s，并且尚未超过 0.34 s 腾空上限，满足时发 +0.25。下层足部在出口外真实承重与受控越边两者都发生后，才发 +0.75。先落脚时由 `reached` 记录，越边时补发。两者同拍时合计 +1，后续不再发放。未受控越边后减速也不能补领。若越边后才超出腾空上限，则取消尚未发放的落地奖励。原始 Stage 3A v1 不受影响。

**越障和 v1 控制项。** 保留历史进度增量 +1、原软匹配增量 +1.5、抬升增量 +1.5，首次撑台 +0.5、首足上台 +1、受控越边 +0.25、下层落脚 +0.75、恢复 +3、完整成功 +4、失败 −5，以及准备和核心期 −0.15/s。v1 连续项为线速度 +1、角速度 +0.5、动作变化 −0.01、关节越限 −2、功率 −0.0005。按原有阶段和前进限制结算，核心期保留 v1 正则。联合混合时两条路径均豁免复位首拍的动作变化。

**Fusion 行走奖励。** 下表为本地 `FusionRewardsCfg` 含父类、`step_terms()` 的源码配置。此机未找到云端的 `model_31000.pt`，无法实测其每项权重。首训按 `fusion_contract["rewards"]` 中实际存在的条目、权重和参数构造，函数、机器人及传感器选择器来自本地。缺失的条目不会被默认补进回报。启动日志 `[Stage 3] Fusion continuous weights` 显示实际生效表，`params/env.yaml` 的 `fusion_rewards` 保留原始表。按当前源码组合，30 个候选项中有 28 个非零连续项。下表权重均为乘 `0.70 g dt` 之前的值，除明确排除项，其余仅在 `g > 0` 的行走、渐退和渐入区生效。

| 原始项 | 源码权重 | 联合任务处理 |
|---|---:|---|
| `track_lin_vel_xy_exp` | +1.5 | 双尺度 0.35 / 0.50，技能接近乘有效前进 |
| `track_ang_vel_z_exp` | +1 | 偏航跟踪，同样限制滞留收益 |
| `lin_vel_z_l2` / `ang_vel_xy_l2` | −1 / −0.05 | 根部竖直速度与横滚俯仰角速度 |
| `energy` / `dof_acc_l2` | −0.001 / −2.5e−7 | 功率和关节加速度 |
| `action_rate_l2` | −0.01 | 按环境逐行豁免复位首拍 |
| `undesired_contacts` | −1 | 允许手膝支撑的核心期关闭 |
| `body_orientation_l2` / `flat_orientation_l2` | −2 / −1 | 躯干及骨盆姿态 |
| `termination_penalty` | −200 | 排除，失败只结算 v1 事件 |
| `feet_slide` / `feet_force` | −0.30 / −0.003 | 摩擦和过载，早期权重以文件内数值为准 |
| `feet_too_near` / `feet_stumble` | −2 / −2 | 脚距、绊脚 |
| `dof_pos_limits` | −2 | 与 v1 越限项交叉渐变 |
| `joint_deviation_hip` / `joint_deviation_arms` / `joint_deviation_legs` | −0.15 / −0.10 / −0.05 | 保留静止门控 |
| `ankle_torque` / `ankle_action` | −0.0001 / −0.001 | 踝力矩和动作 |
| `hip_roll_action` / `hip_yaw_action` | −0.30 / −0.20 | 髋关节动作 |
| `feet_y_distance` | −2 | 原指令与脚距门控 |
| `foot_clearance_reward` | 0 | 旧正奖励关闭，禁止和新版同时计分 |
| `foot_clearance` | −1 | 目标 0.10 m，指令阈值 0.10，减真实支撑面高度 |
| `flight_low_speed` | −1 | 平移 0.10–0.75 m/s，绝对偏航指令低于 0.35 rad/s，双脚腾空均超过 0.06 s |
| `loaded_foot_spin` | −0.12 | 转向和侧移微调，按承重门控 |
| `moving_swing_clearance` | +0.20 | 转向和侧移微调，真实支撑面上的摆脚高度 |
| `turn_flight` | −1 | 纯转向时防止双脚同步跳 |

脚底 site 使用 `(0.04, 0, −0.035) m` 偏移和 `ω × r` 的速度贡献。仅修改奖励私有场景视图中的原点高度。联合任务接触计时与 Fusion 一致，按物理子步更新、阈值 1 N。v1 原有 10 N 计时配置保持不动，真实承重和跌倒仍按 v1 力判据。

**AMP。** 加载 Fusion 的特征版本、数据指纹、分层采样、D 参数、共享 58 维 RMS 及样本数和独立 Adam 状态。四帧来自干净的非腕关节与骨盆系 wrist_roll / ankle_roll，沿用窗内差分。D 默认 232 → 512 → 256 → 1、ReLU，LSGAN 加梯度惩罚 10。预热后，每轮采样完成再按原配置更新，默认每轮 4 次、每次 2048 个 WalkandRun / MotionDecode 分层专家窗和 2048 个回放窗，学习率 1e−4，空池跳过。

三次连续有效转移才形成首窗。`g_amp` 取四帧门控最小值再乘当步有效前进系数，LOCO、起步等待和恢复期免前进限制。差步态仍能入负样本池。零门控、无效状态、CORE、早期恢复、结束或复位断窗。50 Hz 每步风格回报上限 0.024。预热期间只使用已有 D 评分，不更新负样本池和 D。

## 4. EREM 和固定参考时钟

直接复用 Climb58 四组 MirrorCache。边缘中点为原点，前进法向为 x，沿边为 y，竖直为 z。实测骨盆匹配 x、z、投影重力与速度，双踝、腕和膝的位置相对骨盆在边缘系中计算。参考按支撑修正量预计算高度斜率与速度修正。真实足部承重与缓存足底球几何候选分开计算。这里的手腕使用 wrist_yaw，与 AMP 的 wrist_roll 分开。

- NATURAL、NEAR 根据上台或下台方向，同时比较两个分支。保留最多五拍代价，按新到旧 5/4/3/2/1 对齐 `k-i`，缺帧重新归一。用预计算特征、批量矩阵乘法和代价环形缓存，避免逐环境 FK 和保存全量历史特征组合。仅对处于可搜索状态的行接受候选，另存 `ref_group`。
- 下表均为 60 Hz NPZ 源帧闭区间，通过 `source_frame` 选 50 Hz 缓存。根据实际最晚事件选窗。预估阶段不锁定。上台最后调步要求距入口不超过 0.50 m 且有向前趋势，下台最后一步要求距出口不超过 0.35 m、有台面支撑且前脚接近边缘。出口前 0.30 m 内五拍降高至少 0.03 m 或竖直速度低于 −0.25 m/s 可触发下蹲窗。

| 方向 | 预估 | 晚 PREPARE | CORE 接入 |
|---|---|---|---|
| UP | 44–100 | 向前调步 78–100 | 手撑 94–112，膝撑 106–126，首足承重且抬升 ≥0.12 m 用 170–195 |
| DOWN | 250–280 | 最后一步 270–295，下蹲 290–308 | 摆脚 270–300，已下蹲 290–308，骨盆低于 0.50 m 用 304–316，越边 310–320 |

- 同分支连续 3 拍满足最小代价 ≤1.0、两分支代价差绝对值除以代价和加 ε ≥0.15 后可锁定。CORE 入口再给 5 拍，失败则放弃跟踪，物理任务继续。REF 从复位直接沿用原分支与原起点，上台约 44.4，下台 250。无额外锁定奖励。
- 锁定当拍使用 `k_lock`，以后 `k = k_lock + tick_post - tick_lock`。REF 使用 `start_index + tick_post`。始终每控制步前进 1 个缓存下标，不在阶段切换时重选或调速。默认尾界取各组真实末帧，末帧最多奖励一次。
- 评分按各组标准化误差的均方取负指数再加权。骨盆 x/z、重力、踝、腕、膝、关节和骨盆法向/竖直速度的权重依次为 0.20、0.15、0.20、0.15、0.10、0.10、0.10。核宽依次为 0.20/0.15 m、0.30、0.15 m、0.20 m、0.15 m、0.45 rad、0.80/1.00 m/s。下台源帧 304–326 只跟踪竖直速度，位置 x/z 改为 0.2/0.8。保留物理受控越边上限 1.65 m/s 与最大腾空 0.34 s。
- 晚 PREPARE 已锁定时 `w_ref = 0.30 (1-g)`，CORE 为 1，每步最多分别为 0.0018 和 0.006。上台首足承重且手膝卸载或下台首次落地后，0.20 s 渐退。真实恢复、终止、超时、参考耗尽、实际不受控越边，或连续 5 拍骨盆 x/z 误差范数超过 0.40 m 或关节 RMSE 超过 0.75 rad 时释放，当拍归零，不再重开。

## 5. 首轮观察和选模

| 观察顺序 | TensorBoard 重点 | 如何判断 |
|---|---|---|
| 预热 | `Train/critic_warmup_remaining`、`Critic/explained_variance`、`Critic/value_loss`、`Policy/mean_noise_std` | 预热期 std 保持 0.10，关注价值拟合趋势。此时有风格分，D 更新数为零 |
| 自然过渡 | `Transition/{up,down}/{level,last_window_success,window_attempts}`、`Transition/post/` | 两向分别判断，完整成功包括恢复后跟令。不要只看登顶或落脚 |
| EREM 接入 | `Transition/erem/{up,down}/{natural,near,ref}/` 下的 `attempts`、`lock_rate`、`unlocked_at_core_rate`、`source_frame_p50`、`mirror_fraction`、`core_tracked_fraction`、`mismatch_release_rate`、`error/*` | 先检查分母，再对照已锁和未锁的完整成功率。下台另看 `overspeed_rate`、`supported_exit_rate`、`long_flight_rate`、`landing_recovery_rate` |
| 行走保持 | `Transition/gait/{forward,backward,side,pivot,ordinary}/` 下的 `samples`、`error_xy`、`error_yaw`、`slide_mps`、`clearance_m`、`tilt_deg`、`low_flight_rate`、`fall_rate` | 按实发指令分桶，排除临边组。转向另看 `spin_rad_s`。分母为空时省略相应比率 |
| 奖励与 D | `Transition/reward/{v1_control,fusion_control,erem,task_joint,style_raw,amp,final}`、`Fusion/{valid_fraction,D_expert,D_policy,replay_size,disc_updates}`、`Loss/{fusion_lsgan,fusion_gp}` | Runner 的 Mean reward 源自环境。用 `final` 看含 AMP 的每步平均值，比较 `amp` 和 `erem` 的实际量级 |
| 监督和优势 | `Transition/keep/{walk,ref}_{fraction,mse,loss}`、`Transition/advantage/{loco,up,down}/{count,raw_mean,raw_std,mean,std}` | 预热后查看两列占比与损失。非退化组归一化后的均值约 0、标准差约 1 |

两向都有新自然窗口时，用 `min(up, down)` 比较。平地平均速度误差不超过首次配对基准加 0.10 m/s，且得分提高时保留 `best_natural.pt`。`best_balanced.pt` 独立比较满足以下额外限制的配对窗口。两份均使用产生本轮数据的更新前权重。

- 用预热最后 50 轮普通 LOCO 采样建立固定基准，按有效样本数量累加。承重脚竖直力 ≥30 N，取承重脚水平速度的平均值。躯干倾斜取 torso_link 上方向和竖直方向夹角。低速腾空率仅在低速指令样本中统计。`clearance_m` 为两只脚中较高的 site 相对支撑面高度。
- 各限制为基准加 `max(基准 × 25%, 绝对余量)`，足滑余量 0.03 m/s、倾斜 3°、低速双脚腾空率 2 个百分点。配置见 `env.gait`。数据不足时不生成平衡最优文件。查看 `Transition/balance/*` 和 `Transition/selection/{natural_min,flat_error,gait_ok,best_balanced}`，最后用确定性回放核实。

## 6. 实现位置与验证边界

| 位置 | 改动 |
|---|---|
| `source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/` | `__init__.py` 独立注册，`composable_transition_cfg.py` 提取构造入口。新增 `composable_joint_cfg.py`、`joint_walk.py` 和 `agents/instinct_rl_composable_joint_cfg.py` |
| `source/instinct_rl/instinct_rl/composable_parkour/` | `transition_stage3.py` 提取回报与动作掩码接口，`transition_match.py` 暴露膝腕局部坐标。新增 `joint_config.py`、`joint_stage3.py`、`joint_gait.py`、`joint_learner.py`、`erem.py`、`erem_match.py`、`erem_metrics.py` |
| `source/instinct_rl/instinct_rl/algorithms/` | `__init__.py` 导出，`composable_transition_ppo.py` 允许派生类使用独立版本键，新增 `composable_joint_ppo.py` |
| 训练和回放 | `scripts/instinct_rl/train.py` 在建场景前恢复配置，支持目录名含 Hydra 数组的精确路径。`runners/on_policy_runner.py` 加入平衡选模。`scripts/sim2sim/{play_height_995,policy}.py` 接入新目录和格式 |
| `scripts/tests/` | 新增 `test_joint_{erem,stage3,walk,ppo}.py`，更新 `test_sim2sim_height_995.py` 的菜单回归 |

首版 CPU 共 27 项通过，按独立用例计数。包括联合环境 5、EREM 4、行走奖励 3、联合 PPO 3、原 v1 回归 10、回放菜单与键盘 2。使用实际 Climb58 缓存、Fusion 双动作库、小型合成权重与环境替身。验证了四分支选择、坐标变换、源帧和固定时钟、部分复位、尾界释放、关闭与零权重对照、步态基准、台面足高、四帧断窗、有效样本 MSE、优势标准化、预热切换、判别器更新、保存恢复及训练端与回放端确定性动作一致。配置类 CPU 加载通过。`scripts/check_repo.py` 识别到 42 个任务注册。

本次奖励修复新增 3 项 CPU 用例。运行 `test_joint_stage3`、`test_joint_walk`、`test_transition_stage3`、`test_joint_erem` 共 19 项，全部通过。覆盖异常承重保留惩罚、单脚支撑恢复、两种事件顺序和同拍结算、超速、无支撑、超时腾空及 v1 对照。

可在仓库根目录按模块运行新增测试

```bash
python -m unittest scripts.tests.test_joint_erem scripts.tests.test_joint_stage3 \
  scripts.tests.test_joint_walk scripts.tests.test_joint_ppo
```

本次未启动 Isaac Sim、GPU 训练、正式消融或真实权重的 MuJoCo 行为评测。云端两份真实模型与运行环境的兼容性、实际显存和吞吐、匹配置信度分布及步态改善幅度仍需实训确认。没有改动原始教师、数据集或旧训练日志。
