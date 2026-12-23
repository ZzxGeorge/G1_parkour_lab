# Stage 1B.2 · Climb58 镜像教师与地形课程

[原任务书](G1_Stage1B2_Climb58_Mirror_Teacher.md) · [1B.1 参考与接触标注](Stage1B1_Report.md)

本版按最新要求将固定 3 m 方台改为实体平台课程，并按支撑面修正参考。**从零训练一位 PPO Motion Tracking 教师**，四组共享 Actor、Critic、归一化器及 checkpoint。原 Climb58、Fusion、五阶段训练配置和动作数据均保留。尚未启动正式训练。

## 地形与课程

[mirror_terrain.py](../../../source/instinct_rl/instinct_rl/composable_parkour/mirror_terrain.py) 的 `TerrainSettings` 集中定义尺寸、采样幅度、短箱比例、晋级条件和跟踪放宽系数。长度沿入台方向，宽度沿入口边，单位为 m。

| 阶段 | 普通平台长 × 宽 | 相对示范高度差 | 晋级所需四组最低成功率 |
|---|---|---|---|
| 0 · early | 3×3、1.5×1.5、1.5×3、3×1.5 | 0 | 65% |
| 1 · middle | 保留上面四种，增加 1×1.2、1×3、3×1.2 | 均匀 ±0.02 | 75% |
| 2 · late | 同中期 | 均匀 ±0.05 | 保持 |

- 每次复位有 10% 概率用原短箱，约 0.713 × 1.044，保留示范高度、朝向和锚点。其余均匀选取本阶段预设，朝向相对示范随机 ±45°，参考锚点沿选定边缘偏移 ±0.10 m。偏移不改变平台的实际边界。
- 只统计**当前阶段、真实起点**的完整尝试，跌倒和提前失败计入分母。每组至少 512 次后，在 PPO 更新时用四组最低完成率判断，随后清空本窗口。每次最多升一级，下一次复位才切换地形。每组的段内 RSI、完成且选侧正确率另记。这些比例与阈值是本版工程默认值。
- [环境配置](../../../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/mirror_teacher_cfg.py) 使用一组 8 个真实运动学碰撞体，每个环境只有一个在地面上，其余移至地下。按槽位共享网格，躯干上的 `MultiMeshRayCaster` 跟踪实际物体和地面，提供 279 点高程。训练不合成高程。只在复位时批量写入变化环境的位姿。左、右侧出评测按实际边缘交换纵深和横向跨度。

## 参考修正与教师

| 组别 | clip_02 源帧，含端点 | 50 Hz 索引 | 预期领脚 |
|---|---|---|---|
| `up_original` | 0–270 | 0–225 | 右脚先登台 |
| `up_mirror` | 0–270 | 0–225 | 左脚先登台 |
| `down_original` | 250–362 | 0–94 | 左脚先迈向出口 |
| `down_mirror` | 250–362 | 0–94 | 右脚先迈向出口 |

[支撑权重](../../../source/instinct_rl/instinct_rl/composable_parkour/support_height.py) 复用 1B.1 的几何接触事件，在原始 60 Hz 示范上确定过渡区间。以 `δh = 台面高度 − 0.585843 m` 表示高度差，代码从原始箱体元数据计算基准。每个身体点按 `p′ = p + α(t) δh e_z` 修正，过渡用 `3u² − 2u³`。地面支撑脚取 0，台面支撑的脚、膝和腕取 1。骨盆与躯干在源帧 102–205 上升、313–329 下降。205–313 帧全身为 1，落地后保留扶台手的独立过渡，343 帧起全身为 0。镜像交换左右权重。

[缓存](../../../source/instinct_rl/instinct_rl/composable_parkour/mirror_motion.py) 在控制时刻计算每米高度差的位置与速度增量。世界系速度增加 `dα/dt · δh · e_z`，机体系先扣除骨盆增量、旋到机体系再差分。四组只保留一份基础参考和修正系数，不按环境或高度复制整段。运行时 [MirrorBuffer](../../../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/mirror_buffer.py) 在 GPU 批量查表，按平台偏航旋转世界坐标、朝向及速度，再平移到相应边缘。平移仅作用于水平位置，避免叠加两次高度差。RSI、命令、跟踪、终止和误差统计共用当前参考时钟。

原教师没有直接的关节角模仿奖励。保留关节参考、限位和修正后的位置跟踪。仅放宽身体朝向和角速度两项高斯跟踪，令 `k = 1 − 0.35 × (max α − min α) × min(|δh| / 0.05, 1)`，有效标准差为 `σ / √k`。零高度差和全身同一权重时保持原设置。未引入 IK，RSI 写入修正后的根状态和原关节状态，混合支撑时实际末端仍可能与目标有厘米级差异，需观察接触和早期失败。

四组各占约 25% 环境，组内交替从真实起点和随机内帧启动。上台以入口、下台以出口为局部坐标原点，独立计时并在末帧结束。Actor 448 维，含参考 67、高程 279、边缘系骨盆位置及速度 6、本体和上一动作 96。Critic 610 维。保留 29 维动作、`q_default + action`、50 Hz 控制、原 PD、512/256/128 ELU 和 PPO 损失。

## 成功率和存档

[指标](../../../source/instinct_rl/instinct_rl/composable_parkour/mirror_metrics.py) 按实际台面高度和边界区分地面、台面和侧壁。双脚持续 3 步各 ≥30 N、合计 ≥160 N，辅助接触 ≤15 N，骨盆相对支撑面高度 ≥0.68 m、竖速绝对值 ≤0.35 m/s。上台要求曾双足承重且片尾仍在台上恢复，允许末帧换重。下台要求先在台上承重、越过指定边缘、地面承重并恢复。跌倒和跟踪丢失优先于片段超时。

[MirrorTeacherPPO](../../../source/instinct_rl/instinct_rl/algorithms/mirror_teacher.py) 记录 `Mirror/stage`、四组步数占比、完整与 RSI 完成率、上个窗口成功率、骨盆跟踪误差和 `Height/*`。高度差按 cm 分为 `<−2`、`[−2,0)`、`0`、`(0,2]`、`>2`。训练日志结合样本数阅读。评测按四组分别列出各高度区间，无样本区间标为 `null`。只记每个副本的第一次尝试，报告保存到 `logs/composable_parkour/mirror_eval/`。多模型按直行四组中最低的完成且选侧正确率排名，左右侧出单列。

下台训练、晋级和正式评测统一用 `recent_and_live`。越过指定出口且落地后，最近一次连续 3 步双脚稳定承重的确认时刻距片尾须 ≤0.32 s（50 Hz 下 16 步，含边界）。片尾骨盆仍须在出口外，满足总承重、辅助接触、骨盆高度与竖速条件，允许单脚减载。上台判据不变。

在 TensorBoard 对照 `Train/Mirror/down_original/last_window_completion` 与 `last_window_strict_completion`，镜像组同理。两者使用同一窗口。旧判据要求最后 3 步始终双脚稳定承重，仅供对照。正式评测 JSON 中的 `completion_rate` 用新判据，`strict_completion_rate` 用旧判据。独立诊断脚本沿用原有的 `recent_and_live` 和 `strict` 两列。

本版存档仍为 `mirror_teacher_version=2`。续训恢复网络、优化器、归一化和课程阶段。首次加载旧判据的 v2 存档时清空窗口计数和上次成功率，四组各收集至少 512 个当前阶段真实起点回合后重新判断晋级。新版存档记录 `mirror_curriculum.down_success_rule`，后续续训正常恢复统计窗口。固定方台 v1 和旧全局教师不用于本版续训。

## 运行命令

在训练服务器仓库根目录、已激活的 Isaac Lab 环境下执行。冒烟脚本用 64 环境训练 2 轮，写入新建的 `logs/composable_parkour/mirror_smoke.*/`，加载模型后在后期平台上固定升高 5 cm，检查实体位姿和真实射线，四组各评测 2 次。

```bash
bash scripts/composable_parkour/smoke_mirror.sh
```

首个观察节点为 3000 轮，每 500 轮保存一次。单卡先用 4096 环境，若显存紧张改为 2048。

```bash
TASK=Instinct-Composable-Climb58-Mirror-G1-v0
bash train.sh --task "$TASK" --headless --num_envs 4096 --max_iterations 3000
```

将 `RUN` 替换为实际运行目录。续训示例追加 3000 轮，另写新目录。

```bash
RUN="$PWD/logs/instinct_rl/g1_composable_climb58_mirror/<实际运行目录>"
CKPT="$RUN/model_3000.pt"
bash train.sh --task Instinct-Composable-Climb58-Mirror-G1-v0 --headless \
  --num_envs 4096 --resume --load_run "$RUN" --checkpoint model_3000.pt --max_iterations 3000
```

[回放与评测](../../../scripts/composable_parkour/evaluate_mirror.py) 禁用 RSI 和观测噪声。回放不额外扰动，评测初始水平位置和关节角分别扰动 ±0.03 m、±0.03 rad。默认 `square` 为固定 3 m 方台，`short` 为原短箱，`early/middle/late` 固定课程阶段。显式指定 `--height-delta` 时覆盖所有平台的高度差，单位 m，也包括短箱。

```bash
EVAL=scripts/composable_parkour/evaluate_mirror.py
python "$EVAL" --checkpoint "$CKPT" --play up_original --terrain short
python "$EVAL" --checkpoint "$CKPT" --play up_mirror --terrain late --height-delta 0.05
python "$EVAL" --checkpoint "$CKPT" --play down_original --terrain middle
python "$EVAL" --checkpoint "$CKPT" --play down_mirror --terrain late --exit left
python "$EVAL" --checkpoint "$CKPT" --headless --terrain square --episodes 32
python "$EVAL" --checkpoint "$CKPT" --headless --terrain late --episodes 128 --side-exits
python "$EVAL" --checkpoint "$RUN/model_2500.pt" "$CKPT" --headless --terrain late --episodes 128
```

## 本地验证

26 项 CPU 测试通过，含真实示范与左右镜像 4 项、支撑修正 2 项、地形与扫描诊断 4 项、完成判据 7 项、评测 7 项、教师集成 2 项。16 环境 × 24 步使用真实参考和模拟物理输入，完成 PPO 更新、存档、课程恢复和推理对比。`scripts/check_repo.py` 通过，覆盖 38 个 Gym 注册。

本机无可运行的 Isaac Sim、Isaac Lab 和 CUDA。扫描诊断本地使用合成射线，真实接触、射线同步、GPU 吞吐与显存待服务器冒烟验证。当前没有正式训练成绩。
