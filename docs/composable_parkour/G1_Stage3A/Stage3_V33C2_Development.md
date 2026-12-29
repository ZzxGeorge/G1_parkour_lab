# Stage 3 V3.3-C.2 实体平台尺寸课程

2026-12-29 · [开发任务书](G1_Stage3_V33C2_Codex.md)

## 训练改动

独立任务 `Instinct-Composable-Stage3-V33C2-PPO-995D-G1-v0` 从 B 的完整 `model_2500.pt` 微调。训练仍分 LOCO、UP、DOWN 三组，比例 40% / 30% / 30%。沿用 B 的 995D 观测、PPO、AMP、教师 BC、冻结回放、航向奖励、动作承诺、物理恢复和成功判据。尺寸仅用于仿真、采样和统计，部署端照常接收实时指令。

- `composable_v33c2_cfg.py` 复用 Mirror 的实体集合和高程扫描目标。按 `clip_02` 实读 L₀ = 0.712833047 m、W₀ = 1.043843150 m、H₀ = 0.585843027 m。按长度优先排列 16 个槽，Isaac 使用 (W, L, 0.75)，中心高度为环境原点 z + H − 0.375 m。每次只为重置行各抽一次尺寸与高度，调用一次 B 的放置与 IK 绑定。Ground 隐藏全部槽，其余只激活一个。
- `v33c2_stage3.py` 绑定每行真实长宽。UP 固定入口，DOWN 和台面 LOCO 按当前出口定位。载荷、手膝顶面与侧壁、触发、摆脚、落地和错误边缘使用相同边界。UP 使用原 IK，DOWN 使用支撑面线性修正，保持 `shift_z=0`。高度和进场课程独立延续。
- `v33c2_commands.py` 在规划圆弧前把 DOWN 起点分位数映射至可用区间，保留 NATURAL / NEAR 标签。最短台距出口为 0.270–0.443 m。REF 采用原始第 250 帧，距出口约 0.331 m，按实际八个足底球约束平移噪声。站姿采用 0.22 m 水平包络，DOWN 起点另留 0.05 m。空间受限时先缩短圆弧或台面运动段，必要时改为站立或转向。Ground 保留 B 的分布。
- UP 在 reset 时按预期登顶位置、朝向和各候选指令的运动轨迹判断 FOLLOW 能否放下。能放下就沿用 B。否则按 40% 停车、35% 原地转向、25% 短移后停预采样，短移不足 8 拍时改转向。恢复当拍仍消费 CORE 指令，下一拍才切换，停车与短移观察 1.2 s，转向观察 1.8 s，保留最后 0.5 s 按实际指令评分。此规划不预测真实打滑或惯性，意外离台仍算失败。
- `v32_checkpoint.py`、Runner 和 `ComposableV33C2PPO` 完整继承网络、RMS、Adam、冻结教师、AMP 判别器和优化器、回放及步态基线。首次微调从第 0 轮开始，保留 B 的进场与高度等级，重开统计窗口。续训识别 `stage3_v33c2_version=1`，首次重置前绑定等级，恢复配置、各窗口、连续达标次数和驻留轮数。训练配置仍记录 IK 路径与校验值，含路径分隔符的 Hydra 覆盖项不再拼入日志目录名。

## 尺寸与监控

配置位于 `env.v3.size`，固定轴为 3 m。变化轴在本级已开放的候选中独立均匀抽样。

| 等级 | 长度候选 m | 宽度候选 m | 固定 | 仅长 | 仅宽 | 双轴 |
|---|---|---|---:|---:|---:|---:|
| 0 | 1.5 | 1.5 | 40% | 25% | 25% | 10% |
| 1 | 1.5、1 | 1.5、1.2 | 25% | 20% | 20% | 35% |
| 2 | 1.5、1、L₀ | 1.5、1.2、W₀ | 10% | 15% | 15% | 60% |

UP、DOWN 各自从等级 0 开始。当前等级、非 3×3、自然起点且要求翻越的已结束回合进入分母，包括未启动的失败。每 512 次为一个独立窗口，连续两窗达标且本级驻留至少 100 轮后晋级，两档阈值 55% / 60%。旧等级在途回合单列。台面 LOCO 取两方向等级的较小值。最高级下原始尺寸理论占比为 60% / 9 ≈ 6.67%，继续独立抽高度。

首轮 500 轮后先看 `V33C2/up/` 和 `V33C2/down/` 下的 `size_level`、`last_window_success`、`eligible_attempts`、`reset/original_fraction` 和 `original/{attempts,recovery_rate,success_rate}`。结合 `up/post/` 的意外离台、停车位移和有符号偏航、`down/start_limited_fraction` 及 `loco/adjusted_fraction` 判断短台难点。保留 B 高度和旧版各指令统计。

## 本地验证

- 19 项 C.2 测试通过。使用真实 NPZ，每档 12 万次抽样，检查四类概率、16 个槽、独立晋级、异步重置、支撑与侧壁、起点分布、真实 IK 高度插值、改令时序、迁移和同版续训。完整迁移测试使用小型合成 checkpoint，并完成一次 CPU PPO 更新与 MuJoCo 995→29 推理。
- 旧版 Stage 3、Mirror、B 和 C.1 相关回归通过。旧速度指令路径保留固定方台接口。
- MuJoCo CPU 使用双测试权重、2 workers 完成 54 条地形与 24 条航向试次，生成配对表、报告和图。此项只验证执行链路。未在本地加载服务器实际 B 权重，未启动 Isaac Sim 或正式训练。16 槽在 GPU 上的物理碰撞、扫描同步、吞吐和显存待服务器实测。

## 服务器命令

以下命令在已激活的训练环境中执行。新终端先执行公共设置，使用训练 B 时的同一份 IK 缓存。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
TASK=Instinct-Composable-Stage3-V33C2-PPO-995D-G1-v0
B="$PWD/logs/instinct_rl/g1_composable_stage3_v33b_ppo_995d/20261229_155623_Stage3V33B_995D_finetune/model_2500.pt"
IK="$PWD/data/composable_parkour/v33b/climb58_up_ik.npz"
```

### 首次微调

学习率 1e-5，Critic 预热 0 轮，每 100 轮存档。输出在 `logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/`。

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v33b "$B" --max_iterations 500 --logger wandb \
  env.v3.reference.up_mode=support_ik "env.v3.reference.ik_path=$IK"
```

如需先在服务器检查最大尺寸课程，单独执行以下短跑。正式微调仍从 B 启动。

```bash
bash train.sh --task "$TASK" --headless --num_envs 128 \
  --finetune_from_v33b "$B" --max_iterations 2 --logger tensorboard \
  "env.v3.reference.ik_path=$IK" 'env.v3.size.fixed_levels=[2,2]'
```

### 同版续训追加 500 轮

```bash
read -r -p '用于续训的 C.2 .pt 绝对路径 > ' C
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$C")" --checkpoint "$(basename "$C")" \
  --max_iterations 500 --logger wandb
```

### MuJoCo 配对复评

```bash
read -r -p '待评测的 C.2 .pt 绝对路径 > ' C
python scripts/sim2sim/eval_v33c.py --suite sizes e7 heading \
  --baseline-checkpoint "$B" --checkpoint "$C" \
  --trials 20 --seed 42 --workers 8 --output-dir logs/generalization_eval/v33c2
```

`--suite sizes` 复用同一份计划。每个模型 9 组 UP 停车、9 组独立 DOWN、6 组短台持续通过，共 480 次。3×1 m 单列为外推，1.25×1.35 m 单列为未训练组合。加上常规 E7 的 60 次和 12 条平地航向，每个模型 552 条。尺寸组固定 H₀、0.8 m/s、摩擦 0.6，最短台 DOWN 共享扰动分位数。停车差值只使用两边都有完整 1.2 s 的匹配起点。原 C.1 默认评测集合不变。

在输出时间戳目录查看 `summary.md`、`summary.csv`、`paired_trials.csv`、`figures/size_success.png`、`heading/summary.md` 及 `B/`、`C2/` 下的明细和失败样本。
