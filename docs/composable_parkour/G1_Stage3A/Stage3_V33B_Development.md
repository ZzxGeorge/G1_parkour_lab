# Stage 3 V3.3-B 开发记录

2026-12-29 · 从 V3.3-A.1 的 `model_2000.pt` 迁移，单策略 995D PPO，独立注册 `Instinct-Composable-Stage3-V33B-PPO-995D-G1-v0`。新实验保存到 `logs/instinct_rl/g1_composable_stage3_v33b_ppo_995d/`。

## 1. 参考动作与场景

- `v33b_ik.py` 读取原始 Climb58 clip_02 NPZ 和 Rev10 URDF，沿用 1B.2 短箱接触候选、支撑系数、入口重定位与 50 Hz 缓存。原动作 UP 源帧 0–270 对应 226 个时刻。高度按整厘米取 0.47–0.66 m，加上从 NPZ 读取的精确 H0 = 0.585843026638031 m，共 21 个节点。H0 直接复制原数据。
- 混合支撑段以邻近高度热启动，在整段带状 Gauss–Newton 系统中优化骨盆三轴平移和 29 个关节角，固定骨盆朝向和时钟。按 URDF 关节轴和树结构计算点雅可比，处理关节限位、支撑点误差、滑动、净空与修正量的一、二阶差分。针对低平台新增穿透调整了任务书建议的初值，支撑尺度 3 mm、净空 1.2 mm、自由部位 8 cm、根 4 cm、关节 0.25 rad，阻尼步长 0.5，最多 12 次。完整参数见 `SolverConfig` 和生成的 JSON。
- 平滑后由同一根姿态与 q 重新 FK 和求导，导出 18 个 link、世界系和机体系的 14 个字段。`v33b_reference.py` 在设备上按名称对齐，预计算每个节点的边缘系根与 31 维目标。实际高度连续，复位时只更新相邻节点及插值权重。0.623 m 使用 0.62/0.63 两节点，权重 0.7/0.3。IK 目标已经扣除本高度的台沿，不再叠加线性斜率。
- `composable_v33b_cfg.py` 的 B 版 Buffer、`v33b_stage3.py` 和 V3.1 跟踪共享同一查询。REF 初始化沿用源帧 44 附近和 250 起点及原有噪声。动作前第 k 帧做 BC 信任判断，动作后第 k+1 帧做跟踪。DOWN 一直使用原线性参考。保留 V3.1 的边缘 x/z 融合、七组权重、原始监控窗口和物理恢复判据。教师标签仍来自冻结的 Stage 2，未重标冻结回放。
- 每环境仅保留一个 3 × 3 × 0.75 m 实体及其跟随变换的扫描网格。按实际 `sample_group` 在 reset 采样一次，使用 `delta_h = H - H0`，中心高度为 `origin_z + H - 0.375`，额外 `shift_z = 0`。UP 自然起步在地面，DOWN 自然起步在台面。LOCO Ground 移走实体，Platform 与 Edge 保留 H0。真实接触力、AMP 支撑高度和高程扫描共用几何。旧任务沿用其原有厚度。
- Actor、Critic、PD、动作缩放、AMP、BC、Replay 增强、三维改令、动作承诺、长直行与航向奖励沿用 A.1。没有向策略增加真实高度、技能或参考信息。部署只需要 Actor 与 RMS。

## 2. 高度课程和日志

| 等级 | UP 上升量 | DOWN 正落差 | 下一等级门槛 |
|---|---|---|---|
| 0 | 0.54–0.62 m | 0.52–0.63 m | 55% |
| 1 | 0.50–0.64 m | 0.48–0.66 m | 60% |
| 2 | 0.47–0.66 m | 0.45–0.70 m | 保持 |

`env.v3.height` 集中配置。30% H0、50% 全区间均匀、10% 低端、10% 高端，端区各占区间长度的 20%。日志按实际高度归组，H0 单列。每方向独立使用当前高度级的非标称 NATURAL、`requires_cross` 已结束回合，按完整成功率累计不重叠的 512 次窗口。连续两窗达标且本级满 100 轮才晋级。旧等级在途回合保持原高度，不计入新等级窗口。原进场课程独立运行。

关注 `V33B/up/` 和 `V33B/down/` 下的 `height_level`、`eligible_attempts`、`window_attempts`、`last_window_success`、`streak`、`dwell_iterations`、`reset/` 和 `all|h0|low|middle|high/`。分组启动、恢复、完整成功、跌倒和超时以对应全部尝试为分母。UP 另看手膝足条件率、CORE 超时、腕膝踝 x/z 误差，DOWN 看受控越边、过长腾空、落地竖速和恢复后响应失败，两者均报告 BC 可信比例。同步观察 `Transition/up|down/level` 和 `V33A1/`，防止越障改善时丢失直行能力。

## 3. 真实离线验证

本地成功生成 21 × 226 个时刻，无失败。H0 的 14 个 FP32 字段与原缓存最大绝对差为 0。20 个区间中点及 0.623 m 的预计算位置插值，相对插值根和 q 后重新 FK，双腕、膝、踝最大差 **0.1032 mm**，其中 0.623 m 为 **0.0350 mm**。

源帧 114 即缓存索引 95。下表的误差为示范支撑点目标与重定向后几何点的距离。

| 高度 | 线性右膝至踝 Roll | IK 右膝至踝 Roll | 左腕误差 | 右膝误差 | 左足误差 |
|---|---:|---:|---:|---:|---:|
| 0.47 m | 25.778 cm | 31.746 cm | 0.094 mm | 1.538 mm | 0.505 mm |
| H0 | 31.746 cm | 31.746 cm | 0 | 0 | 0 |
| 0.65 m | 36.038 cm | 31.746 cm | 0.206 mm | 0.526 mm | 0.132 mm |
| 0.66 m | 36.750 cm | 31.746 cm | 0.250 mm | 0.736 mm | 0.144 mm |

混合支撑段全库最坏接触 RMS 为 0.569 mm，单点峰值 4.891 mm，附加滑动峰值 1.211 mm/步。关节修正峰值 0.358 rad，逐步变化峰值 0.0352 rad，根修正变化峰值 6.698 mm/步。原始几何穿透峰值 6.489 mm，重定向后全库峰值 6.631 mm。按同一部位同一帧比较，最大新增穿透 0.831 mm，位于 0.48 m。碰撞诊断使用网格顶点与足底球，忽略远离平台的肩部圆柱。几何可达性不能证明物理承重或策略成功。

本地通过新增 9 项 CPU 测试及 39 项旧路线回归，另检查 36 组训练 CLI、491 个 Python 文件和 48 个 Gym 注册。覆盖真实 FK 和速度、H0 等价、参考初始化及跟踪、异步复位、12 万行高度采样、独立晋级和窗口恢复、紧凑模型的完整迁移与续训。合成零动作 B 权重在无 IK 缓存下进入 MuJoCo E7，78 步后摔倒，仅验证加载和运行链路。本机没有可用的 Isaac Sim 运行环境及服务器 A.1 权重，尚未验证 GPU 实体接触、动态射线、实际 PPO 吞吐或策略效果。未开始正式训练。

## 4. 服务器运行

在已激活的 Isaac Lab 环境用同一个 Bash 会话执行。离线生成依赖 NumPy、SciPy、PyTorch，不启动 Isaac Sim。生成一次，保留 NPZ 和同名诊断 JSON，二者均不提交 Git。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
TASK=Instinct-Composable-Stage3-V33B-PPO-995D-G1-v0
A1="$PWD/logs/instinct_rl/g1_composable_stage3_v33a1_ppo_995d/20261229_114247_Stage3V33A1_995D_finetune/model_2000.pt"
IK="$PWD/data/composable_parkour/v33b/climb58_up_ik.npz"
python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
```

首次微调从 0 计轮，继承 A.1 两个网络、Adam 动量、RMS、冻结教师、判别器及优化器、冻结回放、进场等级及有效步态基线。高度等级默认 [0,0]，清空旧晋级窗口与最佳记录。LOCO / UP / DOWN 占 40% / 30% / 30%，固定学习率 1e-5，Critic 预热 0，每 100 轮保存。

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v33a1 "$A1" --max_iterations 1000 --logger wandb \
  env.v3.reference.up_mode=support_ik "env.v3.reference.ik_path=$IK"
```

如需先做两轮 GPU 冒烟，将上条命令改为 `--num_envs 64 --max_iterations 2 --logger tensorboard`，正式训练仍从 A.1 开始。线性消融只需把最后一行换成 `env.v3.reference.up_mode=support_linear`，无须 IK。可追加 `'env.v3.height.fixed_levels=[2,1]'` 固定 UP 和 DOWN 的等级，-1 表示自动。

同版续训示例追加 500 轮。`joint_config` 保存模式与采样配置，`transition_state.height` 保存独立高度课程。首个 reset 前恢复等级。迁机请复制同一份缓存并在命令末尾追加 `"env.v3.reference.ik_path=$IK"`，加载时会核对 SHA-256。

```bash
read -r -p 'B 模型完整 .pt 路径 > ' B
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$B")" --checkpoint "$(basename "$B")" \
  --max_iterations 500 --logger wandb
```

## 5. MuJoCo 配对对照

`B` 可独立设置为待评测 .pt 的绝对路径。先跑 A.1，再把日志打印的 `Run directory` 交给 B。`--cases-from` 已包含初态及所有评测参数。先检查原选模集 E7 和无纠偏直行。

```bash
EVAL=scripts/sim2sim/eval_generalization.py
H0=0.585843026638031
OUT=logs/generalization_eval/v33b
python "$EVAL" --checkpoint "$A1" --experiments 7 --trials 20 --seed 42 \
  --bridge-length 6 --bridge-width 3 --speed 0.8 --friction 0.6 \
  --up-heights 0.45 0.50 "$H0" 0.60 0.65 0.70 --down-heights "$H0" \
  --workers 8 --output-dir "$OUT/a1_selection"
read -r -p 'A.1 的 Run directory > ' PLAN
python "$EVAL" --checkpoint "$B" --cases-from "$PLAN" --workers 8 --output-dir "$OUT/b_selection"
python scripts/sim2sim/eval_heading.py --checkpoint "$A1" "$B" --labels V33A1 V33B --output-dir "$OUT/heading"
```

建议先看 H0 完整 ≥19/20、常规组完整 ≥57/60、上台恢复后到达出口 ≥95%，再看边界高度收益。0.45 和 0.70 m 上台属于课程外。以下 E3、E6、E7 组合计划用于候选复核。E3 的 UP 只把 0.47–0.66 m 作为课程内高度，DOWN 看 0.45–0.70 m。选定少数模型后换种子复核。

```bash
python "$EVAL" --checkpoint "$A1" --experiments 3 6 7 --trials 20 --seed 42 \
  --heights 0.45 0.47 0.50 "$H0" 0.60 0.65 0.66 0.70 \
  --up-heights 0.47 0.50 0.55 "$H0" 0.60 0.65 0.66 \
  --down-heights 0.45 0.50 0.55 "$H0" 0.60 0.65 0.70 \
  --workers 8 --output-dir "$OUT/a1_height"
read -r -p 'A.1 高度复核 Run directory > ' HEIGHT_PLAN
python "$EVAL" --checkpoint "$B" --cases-from "$HEIGHT_PLAN" --workers 8 --output-dir "$OUT/b_height"
```
