# G1 Composable Parkour · Stage 3 V3.2 开发记录

[开发任务书](G1_Stage3_V32_Codex.md) · [V3.1 基线](Stage3_V31_Development.md) · 基线提交 `8bffee9`

V3.2 从预热完成的 V3.1 完整存档微调，目标是改善高速直行、前进转向、连续反向转弯的稳定性，并监测原有上下台能力是否退化。新任务为 `Instinct-Composable-Stage3-V32-PPO-995D-G1-v0`，运行目录为 `logs/instinct_rl/g1_composable_stage3_v32_ppo_995d/`。训练仍用固定 3 × 3 m、台高约 0.585843 m 的平台。旧任务、模型标识和播放器默认场景保留。

## 服务器命令

在已激活 Isaac Lab 环境的仓库根目录执行。首训输入 V3.1 完整模型文件的绝对路径，首轮新增 500 轮。Fusion manifest 必须与原判别器匹配。示例使用 W&B，可将 `--logger wandb` 替换为 `--logger tensorboard`。

```bash
TASK=Instinct-Composable-Stage3-V32-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
read -r -p 'V3.1 完整 checkpoint 绝对路径 > ' V31_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v31 "$V31_CKPT" --max_iterations 500 --logger wandb
```

续训输入 V3.2 文件，示例再追加 500 轮。从本地 `model_500.pt` 继续时，结束编号为 `model_1000.pt`。原始 V3.1 文件无需再次提供。

```bash
TASK=Instinct-Composable-Stage3-V32-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
read -r -p 'V3.2 完整 checkpoint 绝对路径 > ' V32_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$V32_CKPT")" \
  --checkpoint "$(basename "$V32_CKPT")" --max_iterations 500 --logger wandb
```

## 存档与启动语义

| 状态 | V3.1 首次迁移 | V3.2 续训 |
|---|---|---|
| 版本、计数 | 要求 `stage3_v31_version=1`，新运行从 0 计数 | 要求 `stage3_v32_version=1`，恢复本地轮数 |
| 参数与优化器 | 继承 Actor、Critic、探索 std、两组 RMS 和 Adam 动量。同步最终学习率到优化器及预热模块 | 恢复本次训练状态 |
| 监督与 AMP | 加载存档内原始 Stage 2、Fusion 教师及各自 RMS、奖励表、判别器及其统计量和优化器 | 同样从本次存档恢复 |
| 成功回放 | 必须有已冻结、非空的真实成功样本池。保留观测、标签、时刻、容量、计数、游标，不再收集 | 继续使用同一冻结池 |
| 课程与选模 | 继承 UP/DOWN 等级，清空半截窗口、近期统计和旧最佳成绩。沿用有效步态基线，若缺失则用前 50 轮重建 | 恢复各窗口、选模状态与基线重建进度 |
| 配置 | 建场景前只读取旧技能与步态参数和奖励表，保留 V3.2 分组、时长、指令、BC 和显式覆盖 | 从 `joint_config` 恢复本次设置，含新指令表、序列、Walk BC、学习率 |

`--finetune_from_v31` 与 `--resume`、`--init_checkpoint` 互斥。忽略 Stage 2 路径回退，V3.2 文件中的 `v31_source.path` 和 `v31_source.iteration` 记录来源。两种入口均重建固定行分组、当前物理回合、在线历史和 AMP 负样本池，并在课程恢复后复位。启动日志给出来源、分组数量、等级、预热状态、学习率和回放池状态。

## 默认设置

- 2048 个环境，24 步/轮，3 epochs × 4 minibatches，固定学习率 3e−5，跳过 Critic Warmup，首轮即可更新 Actor。冻结 policy RMS，critic RMS 继续更新。每 100 轮保存并保留最终模型、`best_natural.pt` 和 `best_balanced.pt`。
- 仍为单 Actor、995 维输入、527 点真实高程图、五帧历史、29 维动作、50 Hz、action scale 1.0。保留 LOCOMOTION / CORE、原动作与固定时钟、上下台独立课程、CORE 扰动、物理恢复判据和奖励。默认 UP 为 0.40 m、[90, 250]、2.66 + 0.50 s，DOWN 为 0.20 m、[290, 350]。若 V3.1 使用提前触发组，则继承其成对配置。
- 环境编号固定分组，组内优势归一化。2048 个环境对应 820 LOCO、614 UP、614 DOWN。接近和恢复后的技能行走仍归属原组。

| 场景 | 抽样 | 回合上限 | 指令 |
|---|---|---|---|
| Ground | LOCO 复位的 50% | 16 s / 800 步 | 普通指令保持 2–5 s，允许反复进入序列 |
| Platform | LOCO 复位的 25% | 8 s / 400 步 | 每 0.8–1.3 s 重采样，按边缘余量规划，回投后等比限速 |
| Edge | LOCO 复位的 25% | 8 s / 400 步 | 停车、沿边、原地转向、远离 |
| UP / DOWN | 各占全部环境 30% | 10 s / 9 s | 原速度课程 0.6–0.9、0.5–1.0、0.4–1.2 m/s，保留恢复后窗口 |

每次局部复位重写行级截止步数，Critic 沿用该行剩余时间。无提前结束时，三个 LOCO 子类约占 LOCO 步数的 2/3、1/6、1/6。

### 指令覆盖

`env.v3.loco` 集中保存分布与序列参数。普通抽样按站立、前进、纯转、小幅调整、混合、后退、左移、右移、前进转向分配 10/20/10/5/15/10/5/5/20%。前向上限 1.2 m/s，后退与侧移幅值上限 0.7 m/s，偏航上限 1.57 rad/s。

- 前进内部的 [0.11, 0.5]、[0.5, 0.8]、[0.8, 1.0]、[1.0, 1.2] 分别占 15/20/25/30%。余下 10% 等概率取 0.8、1.0、1.2。
- 前进转向固定 vy=0，左右等概率。一般组和高速组各半，分别取 vx 0.4–1.2、0.8–1.2，偏航幅值 0.35–1.57、0.6–1.2。
- 仅 Ground 复位时以 25% 启动序列，普通指令到期或整套结束时以 10% 再抽。一次抽齐全套整数步长，放不下则改发普通指令。A/B/C 保留 Fusion 的停走、后退、侧移、转向规则，分别占 15/15/10%。D、E 各占 30%，每段独立取 1.5–2.5 s。D 为直行 → 转向 → 直行，E 在回正前直接反向转弯。全程保持同一个 vx 和偏航幅值，保留物理、本体历史、动作历史和 AMP 历史。

### Walk BC

在归一化前按实际发出的三维指令和固定组保存决策标签，按时间与环境双索引跟随 minibatch 打乱。只对 V3.1 原有效 Walk 帧计算 `sum(mask × weight × MSE) / max(1, sum(mask))`。不改冻结 Fusion 的虚拟支撑面、AMP 门控或物理奖励。

| 优先级 | 条件 | 默认权重 |
|---|---|---:|
| 1 | UP / DOWN 有效行走 | 1.0 |
| 2 | LOCO 三轴全零 | 1.0 |
| 3 | LOCO vx ≥ 1.0，或 vx ≥ 0.4 且偏航幅值 ≥ 0.35 | 0.25 |
| 4 | 其余有效 LOCO | 0.50 |

总损失沿用 `L_PPO + L_walk + 0.5 L_up + 0.25 L_down + 0.25 L_replay`，回放每 minibatch 分层采样 256 条。比较时从同一 V3.1 存档首训，末尾加 `env.v3.walk_bc.uniform=true` 将四档恢复为 1。阈值可改 `env.v3.walk_bc.fast_vx`、`turn_vx`、`turn_wz`。关闭连续序列可同时加 `env.v3.loco.sequence_fraction=0.0 env.v3.loco.repeat_fraction=0.0`。

## MuJoCo 对照

键盘测试支持 V3.1、V3.2 文件或运行目录。无箱平地的碰撞和扫描均只包含地面。WASD 平移，Q/E 转向，空格停车，L 限速，R 复位。有箱场景可用 G/T 切换箱前和台上。V3.2 滑条和 headless 前进上限为 1.2，V3.1 保持 1.5 m/s。

```bash
read -r -p '模型文件或运行目录 > ' MODEL
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn flat --speed 1.2 --yaw-rate 1.0
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn ground --platform-length 6 --platform-width 2.5 \
  --platform-center 0 0 --spawn-yaw-deg 0 --speed 0.8
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn platform --platform-length 6 --platform-width 2.5 --spawn-yaw-deg 90
```

无窗口对照。两版使用相同初态、摩擦系数和指令。每次生成独立输出目录。最后一条示范单独测试一个固定前进转向指令。

```bash
read -r -p 'V3.1 模型路径 > ' V31_CKPT
read -r -p 'V3.2 模型路径 > ' V32_CKPT
OUT="logs/v32_compare/$(date +%Y%m%d_%H%M%S)"
for version in v31 v32; do
  MODEL="$V31_CKPT"
  if [ "$version" = v32 ]; then MODEL="$V32_CKPT"; fi
  python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
    --headless --spawn flat --suite flat --friction 0.6 --output "$OUT/$version-flat.json"
  python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
    --headless --spawn ground --suite platforms --command 0.8 0 0 \
    --seconds 12 --friction 0.6 --output "$OUT/$version-boxes.json"
done
python scripts/sim2sim/play_height_995.py --checkpoint "$V32_CKPT" \
  --headless --spawn flat --command 1.2 0 1.0 --seconds 8 --output "$OUT/single.json"
```

平地 7 个回合分别为 0.8、1.0、1.2 m/s 直行 8 秒，以及 vx=1.0/1.2 时各两组转向。每段 2 秒，偏航依次为 0、+1、−1、0 或相反。JSON 记录跌倒和时间、有效执行步数、平移与偏航误差、躯干倾角、承重足接触点滑速。提前跌倒时，均值仅覆盖跌倒前的执行段。

平台依次测试 3×3、6×2.5、2.5×6、10×10、3×1.8、1.8×3 m。只有 3×3 属于 V3.2 训练尺寸。Stage 2 已有多尺寸，后两种为其尺度范围内的新组合，长边超过 3 m 的三种超出仓库内 Stage 2 至 V3.2 的默认训练尺寸范围。自定义尺寸以世界 X 为长、Y 为宽。`ascent_recovered` 和 `exited_after_recovery` 分开锁存，后者仅指恢复后骨盆离开台面矩形，不能直接等同于摔倒或下台失败。

## 日志与验证

- `V32/commands/{ordinary,sent}` 分别看普通候选抽样和实际 LOCO 执行步占比。`V32/sequence/{A…E}/{starts,completions}`、`multiple_rate` 查看整套执行情况。`V32/loco/{ground,platform,edge}` 提供步数、占比、回合时长和每千秒跌倒数，Ground 另有 `turn_switches_per_1000_steps`。
- `V32/stability/{forward,fast_forward,turn,turn_entry,turn_sustained}` 比较平移和偏航误差、躯干倾角、承重脚滑速及按暴露时长归一的跌倒数。进入或反转后的前 25 拍单列。训练端沿用承重脚刚体水平速度，MuJoCo 统计实际接触点滑速，两者分别用于同一模拟器内的版本比较。
- `V32/walk_bc/{skill,stand,fast_turn,ordinary}` 提供有效样本数、原始 MSE 和实际加权贡献。持续对照 `Transition/{up,down}/natural/{recovery_rate,success_rate}`、`V31/up/natural/core_timeout_rate`、`V31/replay/replay_mse` 和 `V32/down/{natural,near,ref}/post_*`。比较恢复和后续指令响应时注意各自分母。
- 新增 `v32_checkpoint.py`、`v32_stage3.py`、`v32_commands.py`、`v32_walk.py`、`v32_metrics.py`、`composable_v32_ppo.py`，以及独立环境、指令和 Runner 配置。训练入口与共享模块增加迁移、时刻索引和采样扩展接口。`scripts/sim2sim/height_eval.py` 与现有播放器共用策略和物理模型。
- 12 项新测试和 40 项相关回归通过。使用合成权重、真实 Climb58 缓存及 Fusion manifest，验证迁移和续训、首轮 Actor 更新、教师及回放一致性、步态基线重建、Walk BC 分母、10 万次指令抽样、连续重抽与局部复位。MuJoCo 3.3.7 CPU 无窗口测试覆盖 7 个平地回合与 6 种平台。Runner 配置检查通过，`scripts/check_repo.py` 识别 45 个任务。
- 未启动 Isaac Sim、正式训练或图形窗口。尚无真实服务器权重的对照结果，训练吞吐、稳定性提升与技能保持程度待实测。
