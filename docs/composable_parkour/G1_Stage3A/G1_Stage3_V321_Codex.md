# G1 Composable Parkour · Stage 3 V3.2.1 开发任务书

**基线**　[ZzxGeorge/G1_parkour_lab](https://github.com/ZzxGeorge/G1_parkour_lab) 的 Stage 3 V3.2。请在本地仓库完成实现、针对性测试和开发记录，保留 V3.2 可独立运行。训练由用户在单卡服务器上启动。

**核心场景**　机器人沿圆弧靠近台沿。操作者持续按住 W+Q 或 W+E，机器人已经撑手，右膝却上不了台面。本版要让机器人带着真实转向惯性进入动作，在持续或突变的复合指令下完成上台、下台，恢复后重新跟随当前指令。

## 1. 交付范围

| 项目 | 约定 |
|---|---|
| 独立 Gym 任务 | `Instinct-Composable-Stage3-V321-PPO-995D-G1-v0` |
| 实验目录 | `logs/instinct_rl/g1_composable_stage3_v321_ppo_995d/` |
| 存档标识 | `stage3_v321_version=1` |
| 首次微调 | `--finetune_from_v32 <完整的 V3.2 checkpoint>` |
| 同版续训 | 沿用 `--resume --load_run ... --checkpoint ...` |
| 开发记录 | `docs/composable_parkour/G1_Stage3A/Stage3_V321_Development.md` |

沿用 V3.2 的 40% LOCO、30% UP、30% DOWN 固定环境分组，保持 LOCO 训练、3 m × 3 m 的 Climb58 平台、原动作、固定参考时钟、上下台独立课程、奖励、损失权重、终止及晋级规则。保留 995 维 Actor、527 点真实高程图、五帧本体历史、29 维动作、50 Hz 和 action scale 1.0。沿用原有 AMP 与 Walk BC 门控。无需添加 EREM、镜像、PREPARE、进度奖励或新的动作成功奖励。

APPROACH、CORE、恢复和 FOLLOW 用于描述训练行为。复用现有 `started / core / recovered / post_ticks`。Actor 始终读取实时指令。部署端仍只运行原观测接口的学生策略，不增加阶段观测、自动清零指令或播放参考动作的逻辑。

## 2. 统一偏航采样

机体系指令记为 `(vx, vy, wz)`，前两项单位为 m/s，`wz` 是绕 z 轴的角速度，单位为 rad/s。

**APPROACH、CORE 和 Replay 增强共用同一个偏航采样函数。** 对每次需要新生成转向量的样本，按下表抽一次并在该指令段内保持。

| 概率 | wz |
|---:|---|
| 95% | 均匀采样 [-1.57, 1.57] |
| 2.5% | 精确取 +1.57 |
| 2.5% | 精确取 −1.57 |

满幅采样总概率由 `env.v3.commands.yaw_full_scale_probability` 配置，默认 `0.05`。正负满幅各占总概率的一半，剩余概率用于均匀采样。

概率以需要转向的抽样为分母。保留接近零的小角速度，不设最小转速。直行、纯侧移、停止等规定零偏航的指令保持零。HOLD 原样保留已发出的三维入口指令，不重采样。反向转弯可对已抽到的偏航取反。不要改变 V3.2 的普通 LOCO 分布。

## 3. APPROACH · 复合接近与圆弧初始化

### 3.1 采样层级

保留原 `forward / stop / restart / withdraw` 意图和比例、等待、暂停、撤销与重启语义。独立增加接近方式字段。仅对 UP、DOWN 的 `requires_cross` 样本抽取下表，含重启后要翻越的样本。停止与撤销样本仍用于学习接近时放弃翻越，保留沿边撤销的坐标变换。重启时恢复相应接近计划。

| 接近方式 | 概率 | vx | vy | wz |
|---|---:|---|---|---|
| 直行 | 60% | 原课程 | 0 | 0 |
| 前进＋侧移 | 10% | 原课程 | ±U(0.05, 0.20) | 0 |
| 前进＋转向 | 20% | 原课程 | 0 | 第 2 节 |
| 前进＋侧移＋转向 | 10% | 原课程 | ±U(0.05, 0.20) | 第 2 节 |

侧移左右等概率。沿用原三级前进速度范围 0.6–0.9、0.5–1.0、0.4–1.2 m/s 和已有锚点。侧移幅度与转向方向独立采样。转向类样本在最后一段接近过程中持续发出复合指令，跨过触发时刻也不自动清除 vy 或 wz。

### 3.2 先抽计划，再写初态

现有 `reset_transition()` 先调用 `task.draw(ids)`，再写入仿真，最后 `task.reset()` 才调用技能指令复位。把影响几何的参数提前到 `draw(ids)` 或等价的写入前钩子，一次采样并缓存。后续发布指令消费同一份计划。局部复位只更新指定行，重复读取指令不推进时间。

- **NATURAL / NEAR** 在边缘局部坐标系内反推接近起点。保留原有等待、初始状态来源和课程噪声，直行样本沿用原路径。
- **REF** 保留原参考位姿、速度和关节初始化，不覆盖参考状态。可按同一张表发指令，单独统计，避免把 REF 当成有完整圆弧助走的样本。
- **触发** 沿用当前配置的 `trigger_distance`。默认 UP 距台沿 0.40 m，DOWN 为 0.20 m，若来源启用了提前触发则继承配套参考帧。期望到达触发位置时身体朝向接近边缘法向，目标误差在 ±10° 内。该角度用于生成初态和诊断，保留现有真实位置与法向指令投影判据，不加新的硬门槛。

### 3.3 圆弧实现建议

以边缘法向为 x、切向为 y，名义入口为 `p* = (−d_trigger, y*)`，期望身体偏航为 `ψ*`。给定机体系速度 `v = (vx, vy)`、偏航角速度 `ω` 和复合指令持续时间 `T`，可按下式反推末段起点。内部角度用弧度，`R` 是平面旋转矩阵。

```text
θ  = ω T
ψ0 = ψ* − θ
p0 = p* − T sinc(θ / 2) R(ψ* − θ / 2) v
sinc(x) = sin(x) / x，sinc(0) = 1
```

用 PyTorch 时对应 `torch.sinc(θ / (2 * torch.pi))`。公式包含 vy，零角速度下自然退化为直线。身体朝向和速度方向在有侧移时可以不同。

- 对能直接走完整段圆弧的样本，从起步起保持组合指令。远距离或大角速度时，可在末段弧线前增加沿 `ψ0` 的直行段，按实际进度切入弧线。建议末段先取 0.3–0.6 s，转角上限约 40°，均可配。
- 检查名义路径确实从入口一侧接近，DOWN 起点与助走路径留在台面范围内。空间不足时先缩短弧段或调整前缀和横向落点，保留采样的满幅 wz。统计回退情况，避免几何筛选悄悄丢掉高角速度样本。
- 这些计算只生成初态和外部指令。进入 CORE 时保留真实姿态、速度、历史和接触状态，不瞬移、不强制回正、不清除转向惯性。

## 4. CORE · 三维指令计划

入口第一个控制步保持实际三维指令，锁存原始 `entry_command`。独立抽取以下计划。表中 U 为均匀采样，± 表示左右等概率。前进分量优先复用当前样本的正向课程速度。

| 计划 | 概率 | 指令或行为 |
|---|---:|---|
| HOLD | 35% | 全程保持入口三维指令，包括 W+Q/E |
| STOP | 15% | (0, 0, 0) |
| BACKWARD | 5% | (−0.3, 0, 0) |
| SIDE | 5% | (0, ±0.4, 0) |
| TURN | 5% | (0, 0, 第 2 节采样值) |
| FORWARD_TURN | 15% | (vx, 0, 第 2 节采样值) |
| FORWARD_SIDE | 5% | (vx, ±U(0.05, 0.2), 0) |
| MIXED | 10% | (U(−0.3, 1.2), U(−0.4, 0.4), 第 2 节采样值) |
| MULTI | 5% | 两次或更多分段切换，保留原后退→停止，加入撤销转向、反向转弯等序列 |

- 用具名配置映射概率。兼容旧 `CORE_NAMES` 和统计代码里已有的 MULTI 编号，避免表格顺序改变旧语义。
- 按 UP、DOWN 各自的参考时长选取切换点，覆盖早、中、晚段，使用分段常值指令。每个计划在复位时决定，不逐帧抽噪声。
- **保证四种情况有真实样本**。持续 W+Q/E，直行后在撑手抬腿阶段叠加转向，W+Q/E 后只松转向键，左转进入后改右转或反向。后两种可放在 MULTI 第一段切换中。UP 可将部分早期切换对齐首次有效手撑后的下一控制步，未发生手撑时按预设早期时刻切换。DOWN 沿用其较短的参考时钟。
- 保持原物理恢复判据。导致恢复的动作仍按 CORE 计分，下一决策步恢复跟随最新有效指令，沿用原 post 窗口和合法后续换令。无需补执行中间积压的指令。

## 5. 监督与 Replay

### 5.1 学生与 Stage 2 教师分开接收指令

| 使用方 | CORE 中的指令 |
|---|---|
| 学生 Actor | 当前实时三维指令，含 HOLD、换向和停止 |
| Stage 2 Skill BC 教师 | `(clamp(vx_entry, 0.4, 1.2), 0, 0)` |
| Critic 与诊断 | 保留现有真实入口指令和当前观测语义 |

在 `ComposableV3PPO._stage2_input` 的 V3.2.1 覆盖实现中，仅在教师原始输入副本上替换指令，再应用教师自身 RMS。保留真实扫描、本体历史和已执行动作，保留原 BC 可信掩码。该改动覆盖 UP 与 DOWN，不影响 Fusion 教师、Walk BC 或学生输入。

### 5.2 冻结成功回放的指令增强

沿用 V3.2 存档中的 UP 成功回放池及原有分层采样。无需收集新回放，也不创建 DOWN 回放池。

1. 使用 `replay.sample()` 返回的 `raw, labels, ticks`。只对 `ticks × dt ≥ 0.20 s` 的样本以 50% 概率增强。50 Hz 下从 tick 10 起计。
2. 在采样副本上仅替换当前速度指令。默认三维范围同 MIXED，wz 严格复用第 2 节。用现有 `COMMAND` 切片定位，995 维原始输入中为 `[527:530]`。保留其余维度和原有 29 维监督标签。
3. 增强后仅应用一次冻结的学生 RMS，随后计算原 Replay MSE。保持原批量和权重，沿用 V3.2 默认 `replay_coef=0.25`。不额外叠加一份损失。
4. 保持回放池内容、在线 PPO 轨迹、old log-prob、GAE、AMP 样本不变。提供增强开关、概率和起始时间，方便消融。

### 5.3 真实速度扰动，默认关闭

实现独立开关。开启后仅在首次进入 CORE 时按 15% 概率施加一次机体系横向速度增量 `Δvy ∼ U(−0.2, 0.2) m/s` 和绕竖直轴的偏航角速度增量 `Δwz ∼ U(−0.3, 0.3) rad/s`。按仿真写入接口转换到正确坐标系，保留其余真实速度分量。一次触发只执行一次，不在重复发布指令时重复施加。关闭时不额外写仿真状态。

## 6. 迁移、续训与代码入口

沿用 V3.2 首次迁移与同版恢复的组织方式。用独立的 V321 配置和最少量公共钩子扩展旧实现，避免整套复制。下列路径相对于本地仓库根目录。

| 工作项 | 优先阅读的代码 |
|---|---|
| V3.2 行为与服务器命令 | `docs/composable_parkour/G1_Stage3A/Stage3_V32_Development.md` |
| 场景注册、复位及指令发布 | `source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/` 下的 `__init__.py`、`composable_transition_cfg.py`、`composable_v3_cfg.py`、`composable_v32_cfg.py`、`composable_v32_velocity.py` 及 `agents/` |
| 计划、事件、课程和回放 | `source/instinct_rl/instinct_rl/composable_parkour/` 下的 `transition_sampling.py`、`v3_commands.py`、`v3_stage3.py`、`v31_replay.py`、`v32_stage3.py`、`v32_checkpoint.py` 及各版 metrics |
| 教师与损失 | `source/instinct_rl/instinct_rl/algorithms/` 下的 `composable_v3_ppo.py`、`composable_v31_ppo.py`、`composable_v32_ppo.py` 及算法导出 |
| 训练与加载 | `scripts/instinct_rl/train.py`、`source/instinct_rl/instinct_rl/runners/on_policy_runner.py` |
| MuJoCo | `scripts/sim2sim/play_height_995.py`、`policy.py`、`height_eval.py` |

**V3.2 → V3.2.1 首次微调**　迁移完整 Actor、Critic、探索标准差、两组 RMS、优化器及动量、冻结教师及 RMS、Fusion 判别器与优化器、奖励表、UP/DOWN 等级、有效步态基线及非空冻结回放池。保留池中的数据、标签、ticks、容量和游标。跳过 Critic 预热。清空未完成的统计窗口和旧最佳成绩，新运行从第 0 轮计数，保留来源路径及原迭代数，兼容已有 `v31_source` 字段。

建场景前先恢复可复用配置，再应用本版新增配置及显式覆盖。避免旧存档中的六类 CORE 概率覆盖九类计划。采样参数、开关和实际生效配置写入本版 checkpoint。沿用 V3.2 学习率与训练默认值，首轮建议新增 500 轮，每 100 轮保存一次。

**V3.2.1 → V3.2.1 续训**　恢复本版迭代数、配置、课程、监控窗口、优化器、选模状态及冻结池。无需重新提供 V3.2 文件。保留 V3.2 原首训与续训入口。MuJoCo 支持新版本标识和目录发现，前进上限沿用 1.2 m/s，键盘偏航上限为 1.57 rad/s。

## 7. 诊断与验收

### 7.1 训练曲线

保留原指标与选模规则，在 `V321/` 下增加少量分组统计。优先复用 V3.1 的手、右膝和足部接触判据，以及 V3.2 的恢复后指标。

- 按 UP / DOWN 分开，分别按接近方式和 CORE 实际发出的指令统计样本数、启动率、恢复率、完整成功率、摔倒率和超时率。接近方式包含未启动的样本，CORE 指标只统计实际进入的样本。区分 HOLD 里的直行与持续转弯，未发出的计划不算已执行。
- UP 重点记录 `hand_to_knee_rate`。分母为出现有效手撑的回合，分子为其中右膝在首次手撑同时或之后有效支撑台面的回合。单列直行、持续前进转向、撑手后加转向三组。区分 CORE 卡住、恢复后失稳和恢复后未跟随指令。
- 记录入口实际航向误差、实测 vy 与 wz、圆弧计划回退比例、正负满幅抽样数与实际执行数、Replay 合格样本数及增强比例。满幅概率按抽样次数核对，避免把长时间 HOLD 的帧数当成抽样次数。

### 7.2 MuJoCo 对照

复用 Python sim2sim。以 3 m × 3 m 的 Climb58 台子为主，分别从地面和台上测试。优先复用现有 headless 脚本或提供简短可复现的操作步骤。用相同初态、指令和摩擦条件对比 V3.2 与 V3.2.1。建议先用 vx=0.8 m/s，转向覆盖左右与 ±1.57 rad/s，侧移覆盖 ±0.2 m/s。

| 编号 | 接近 | 动作开始后 | 重点观察 |
|---|---|---|---|
| 1 | 直行 | 保持直行 | 原有能力 |
| 2 | 直行 | 全松 | 动作能否完成 |
| 3 | 直行 | 保持前进，叠加转向 | 撑手后右膝能否上台 |
| 4 | 圆弧接近 | 持续前进＋转向 | 用户当前失败场景 |
| 5 | 与第 4 组相同 | 只松转向键 | 残余转向惯性的影响 |
| 6 | 前进＋左转 | 前进＋右转，并测试反向 | 反向切换 |
| 7 | 前进＋侧移 | 持续前进＋侧移 | 横向偏移 |
| 8 | 复合接近 | 三维分段切换 | 动作完整性与恢复后响应 |

第 1、3 组保持相同接近过程，第 4、5 组也保持相同接近过程。UP 尽量在首次手撑时切换，DOWN 在开始迈出时切换。事件只用于测试脚本发令及记录，不能作为部署输入。检查 LOCO 原有前进转向与入口停车、撤销仍然可用。

### 7.3 最小交付

在 `scripts/tests/` 复用现有 CPU 测试框架，覆盖以下关键路径即可。

1. 三处角速度采样、两张概率表、零角速度与满幅圆弧、局部复位、HOLD 跨入口和恢复后换令。
2. 同一观测下学生看到实时指令，教师只看到入口直行指令。Replay 的时间掩码、指令切片和原池不变。物理扰动默认关闭，开启后每次最多施加一次。
3. 用小型合成存档验证首次迁移、同版续训和 MuJoCo 版本识别。保留 V3.2 主要回归测试。

开发记录写明改动、默认值、实际运行的测试及结果，给出可复制的服务器首次微调、续训、关闭 Replay 增强和 MuJoCo 上下台回放命令。没有真实权重或 GPU 时直接列出待服务器验证的项目，不启动正式训练，不虚报成功率。

## 8. 预期使用方式

以下是本版开发完成后应支持的命令。由 Codex 在开发记录中按最终接口核对。路径变量由实际选定的完整 checkpoint 提供。

```bash
TASK=Instinct-Composable-Stage3-V321-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"

# 首次从 V3.2 微调
read -r -p 'V3.2 完整 checkpoint 路径 > ' V32_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v32 "$V32_CKPT" --max_iterations 500 --logger wandb

# 已有 V3.2.1 模型后，同版续训
read -r -p 'V3.2.1 完整 checkpoint 路径 > ' V321_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$V321_CKPT")" \
  --checkpoint "$(basename "$V321_CKPT")" --max_iterations 500 --logger wandb

# MuJoCo 键盘测试，ground 从箱前开始，platform 从台上开始
python scripts/sim2sim/play_height_995.py --checkpoint "$V321_CKPT" \
  --spawn ground --platform-length 3 --platform-width 3 --speed 0.8 --yaw-rate 1.57
python scripts/sim2sim/play_height_995.py --checkpoint "$V321_CKPT" \
  --spawn platform --platform-length 3 --platform-width 3 --speed 0.8 --yaw-rate 1.57
```
