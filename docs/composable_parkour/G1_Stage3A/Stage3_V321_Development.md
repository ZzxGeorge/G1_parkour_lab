# Stage 3 V3.2.1 · 带转向惯性进入翻越

基于 [V3.2](Stage3_V32_Development.md) 开发，需求见 [任务书](G1_Stage3_V321_Codex.md)。重点检验持续按住 W+Q/E 时能否从手撑过渡到右膝承重，并在恢复后重新跟随当前指令。代码和 CPU 链路已验证，策略表现待真实权重对照。

| 项目 | 设置 |
|---|---|
| Gym 任务 | `Instinct-Composable-Stage3-V321-PPO-995D-G1-v0` |
| 实验目录 | `logs/instinct_rl/g1_composable_stage3_v321_ppo_995d/` |
| 存档 | `stage3_v321_version=1`，保留 `v31_source`，新增 `v32_source.path / iteration` |
| 默认规模 | 2048 环境，24 步/轮，3 epochs × 4 minibatches，沿用 V3.2 学习率（标准配置 3e-5），跳过预热，追加 500 轮，每 100 轮保存 |
| 延续项 | LOCO/UP/DOWN 为 40%/30%/30%，3 m × 3 m 平台，单原动作和固定时钟。保持 V3.2 普通行走分布、课程、奖励、AMP、Walk BC、终止及选模 |
| 部署接口 | 995D，527 点真实高程图、实时指令、五帧历史，29 个动作，50 Hz，action scale 1.0。无需阶段输入或额外控制器 |

## 1. 训练和续训

在已激活 Isaac Lab 的服务器仓库根目录执行。使用含非空冻结 Successful Motion Replay 的完整 V3.2 存档。Fusion manifest 及数据需与判别器匹配。

```bash
git pull --ff-only origin main
TASK=Instinct-Composable-Stage3-V321-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
read -r -p 'V3.2 完整 checkpoint 绝对路径 > ' V32_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v32 "$V32_CKPT" --max_iterations 500 --logger wandb
```

同版续训示例再追加 500 轮，例如从 `model_500.pt` 接到 `model_1000.pt`。无需再提供 V3.2 文件。

```bash
TASK=Instinct-Composable-Stage3-V321-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
read -r -p 'V3.2.1 完整 checkpoint 绝对路径 > ' V321_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$V321_CKPT")" \
  --checkpoint "$(basename "$V321_CKPT")" --max_iterations 500 --logger wandb
```

消融从同一份 `V32_CKPT` 新开实验。以下仅关闭 Replay 指令增强，保留原损失。单独开启真实扰动时将最后一行替换为 `env.v3.perturbation_enabled=true`。

```bash
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v32 "$V32_CKPT" --max_iterations 500 --logger wandb \
  env.v3.replay_augmentation_enabled=false
```

首次迁移在建场景前恢复 V3.2 可复用配置，跳过旧六项 `core_probs` 与固定 `yaw_rps`，保留新版参数和显式 Hydra 覆盖。迁移 Actor、Critic、探索标准差、两套 RMS、优化器与动量、冻结教师及归一化器、Fusion 判别器和优化器、奖励表、上下台等级、有效步态基线和冻结回放池（含容量、游标、标签和 ticks）。基线无效时沿用 V3.2 重建机制。新实验从 0 轮开始，清空未满统计窗口与旧最佳成绩。同版续训按存档恢复生效配置、轮数、课程窗口、监控和选模状态。两种加载方式都重新初始化物理回合与在线历史。

## 2. 指令和监督

### 接近与出生几何

保留前进、停车、暂停重启、撤回 70/10/10/10%。仅需跨越的 UP 和 DOWN 抽取接近方式，含重启样本。侧移和转向独立。APPROACH、CORE 和 Replay 增强统一采用 95% 均匀采样 [−1.57, 1.57] rad/s，2.5% 精确 +1.57，2.5% 精确 −1.57。HOLD 和反向复用已有转速。

`env.v3.commands.yaw_full_scale_probability=0.05` 表示正负满幅合计 5%，两端均分。首次微调默认使用该值。同版续训默认沿用存档分布，旧版单侧参数按两倍换算为总概率。要让旧实验切换到新分布，在续训命令末尾追加该参数。

| 接近 | 概率 | 指令 |
|---|---:|---|
| 直行 | 60% | 原课程 vx，保留速度锚点 |
| 前进侧移 | 10% | 加 ±U(0.05, 0.20) m/s |
| 前进转向 | 20% | 加上述转速 |
| 三维复合 | 10% | 同时加侧移和转向 |

`draw(ids)` 在写入仿真前缓存计划。NATURAL 和 NEAR 在边缘系内保留原抽样距离、等待和入口噪声，目标航向偏差不超过 10°。设目标朝向为 ψ*，末段转角 θ = wz T，名义位移为 `T sinc(θ/2) R(ψ*−θ/2) (vx, vy)`，起始朝向为 ψ*−θ。短程按距离反解时长，零转速退化为直线。长程先直行，按实际 x 进度进入 0.30–0.60 s 的末段，转角上限 40°。检查起点、连接点及弧线的横向范围，预留 0.25 m 台面侧边余量。空间不够时依次尝试原时长的 75%、50%、25%、12.5%、0%，保留抽到的转速并记录回退。REF 保留参考初始化，单列接近指标。

普通触发距离 UP 0.40 m、DOWN 0.20 m，继承来源启用的提前上台组合时为 0.58 m 和第 78 帧。保持原位置和法向指令投影判据。进入 CORE 时保留位姿、接触、惯性和历史。

### CORE 与恢复

首步锁存真实三维入口指令。`env.v3.commands.core_probs` 按名称配置，旧编号 MULTI=5 保留。每回合一次性决定计划及切换时间，按上下台各自参考时长安排。

| 计划 | 比例 | 切换内容 |
|---|---:|---|
| hold | 35% | 维持完整入口指令 |
| stop | 15% | 清零 |
| backward | 5% | vx = −0.3 |
| side | 5% | vy = ±0.4 |
| turn | 5% | 纯转向 |
| forward_turn | 15% | 原 vx 加转向 |
| forward_side | 5% | 原 vx 加 ±U(0.05, 0.20) |
| mixed | 10% | vx ∈ [−0.3, 1.2]，vy ∈ [−0.4, 0.4]，转速同上 |
| multi | 5% | 后退再停、松开转向再停、反转再直行或加转向再反转 |

直行上台后加转的计划中，默认一半在首次有效手撑后的下一拍换令，最晚在参考时长 40% 处切换。其余按原时钟分布。产生恢复的动作仍归 CORE，下一拍跟随最后实际发出的指令，并允许原有 post 换令，跳过未执行的中间计划。

### 教师、回放与物理扰动

- 学生持续读取实时三维指令。UP/DOWN CORE 的 Stage 2 教师只在观测副本 `[527:530]` 使用 `(clamp(vx_entry, 0.4, 1.2), 0, 0)`，再过教师 RMS。真实扫描、历史、BC 可信掩码及 Fusion 教师保持原样。
- `env.v3.replay_augmentation_enabled=true`。仅在冻结池采样副本中，对 `ticks × dt ≥ 0.20 s`（tick 10 起）以 50% 概率替换指令，分布同 MIXED。可调 `replay_augmentation_start_s`、`replay_augmentation_probability`。只过一次学生 RMS 和原 Replay MSE，标准批量 256、系数 0.25。冻结池、标签、在线轨迹及 PPO、GAE、AMP 样本保持原样。
- `env.v3.perturbation_enabled=false`。打开时首次入场以 15% 概率加 Δvy ∈ [−0.20, 0.20] m/s、Δwz ∈ [−0.30, 0.30] rad/s。按机身 yaw 将侧向增量旋转到世界系，绕世界 z 轴叠加角速度，仅写选中行一次。参数为 `perturbation_probability`、`perturbation_vy`、`perturbation_wz`。

## 3. 观察哪些曲线

- 优先比较 `V321/up/{straight,sustained_turn,turn_after_hand}/hand_to_knee_rate`。分母为有有效手撑的回合，分子要求首次手撑同时或之后右膝有效承重。结合 `hand_episodes`、`core_timeout_rate`、`post_unstable_rate` 和 `post_response_failure_rate` 判断失败发生在哪一步。后两项可以重叠。
- `V321/{up,down}/{approach,ref_approach,core}/<类别>/` 包含样本数、启动率、恢复率、完整成功率、摔倒率、超时率。接近统计包含未启动的需跨越样本，恢复率分母为已启动回合。CORE 按实际发令归类，未切换就结束的样本按真实入口 HOLD 归类。旧 `V3/*/command` 保留计划口径。
- 同看 `entry/heading_error_deg`、`entry/abs_vy`、`entry/abs_wz` 和 `arc_fallback_rate`。入口数据在可选扰动前测量。`V321/yaw/{approach,core,replay}` 的正负满幅比例按新抽样次数统计，跨入口连续持令只算一个实发段。`V321/replay/augmented_fraction` 的分母是达到时间门槛的样本。
- 保留原有 DOWN、LOCO 和选模曲线，确认转向改善没有牺牲直行、下台或恢复后的速度响应。

## 4. MuJoCo 同条件对照

键盘模式可自由修改指令。W 前进，Q/E 转向。分别从地面、台面测试。前进上限 1.2 m/s，偏航上限 1.57 rad/s。

```bash
python scripts/sim2sim/play_height_995.py --checkpoint "$V321_CKPT" \
  --spawn ground --platform-length 3 --platform-width 3 --speed 0.8 --yaw-rate 1.57
python scripts/sim2sim/play_height_995.py --checkpoint "$V321_CKPT" \
  --spawn platform --platform-length 3 --platform-width 3 --speed 0.8 --yaw-rate 1.57
```

批量比较使用同一套起点、指令规则、摩擦和平台。先设置上文两份权重路径。建议先看 `4_hold_left/right` 与 `5_release_left/right`，再看 `1_straight` 与 `3_add_left/right`。

```bash
OUT=$(mktemp -d -p . v321_eval_XXXXXX)
for tag in v32 v321; do
  ckpt="$V32_CKPT"
  if [ "$tag" = v321 ]; then ckpt="$V321_CKPT"; fi
  for spawn in ground platform; do
    python scripts/sim2sim/play_height_995.py --checkpoint "$ckpt" \
      --headless --spawn "$spawn" --suite skills --friction 0.6 \
      --output "$OUT/$tag-$spawn.json"
  done
  python scripts/sim2sim/play_height_995.py --checkpoint "$ckpt" \
    --headless --suite flat --friction 0.6 --output "$OUT/$tag-flat.json"
done
```

每个起点 16 个试次，含 8 组技能场景的左右方向和入口停车、撤回。默认 vx=0.8、vy=±0.2、wz=±1.57。上台取首次手腕承重，下台取单脚支撑且卸载脚趾越边，事件发生后的下一拍换令。没有事件就保持原指令。JSON 记录实发时长、支撑和恢复时间、摔倒、恢复后首秒误差与有效步数。事件只用于无界面测试。

## 5. 实现边界与验证

- 新增 `composable_v321_cfg.py`、`instinct_rl_composable_v321_cfg.py` 与独立注册，`v321_arc.py`、`v321_commands.py`、`v321_stage3.py`、`v321_metrics.py` 和 `composable_v321_ppo.py` 分别实现接近几何、指令、状态、统计及监督。共用旧版的时钟、奖励、回放和 PPO，旧任务默认路径保持原语义。
- `v32_checkpoint.py`、`train.py`、`on_policy_runner.py` 及算法导出接入双版本迁移。MuJoCo 在 `policy.py`、`play_height_995.py`、`height_robot.py`、`height_eval.py` 增加版本和场景支持，`height_skills.py` 实现指令脚本。
- 与任务书的实现细节差异为保留原 x 距离后反解短弧、用实际进度接入末段、给手撑对齐设置 40% 的时间上限。MuJoCo 固定采用 0.8 m 直线助跑加 0.4 s 名义转弯段以便配对。MuJoCo 下台使用真实接触近似 Isaac Lab 的受控越边和恢复条件，两个引擎的成功率不能直接等同。
- 本机分组执行 57 项 CPU 测试通过。新增 `test_v321_commands.py`、`test_v321_metrics.py`、`test_v321_checkpoint.py`、`test_sim2sim_v321.py`。覆盖 6 万条指令计划、零速和满幅弧线、暂停重启、局部复位、撑手换令、恢复、单次速度写入、Replay 边界与原池隔离、教师输入、统计和迁移续训。包含 V3、V3.1、V3.2 相关回归和 26 项 MuJoCo/策略工具测试。`scripts/check_repo.py` 通过 451 个 Python 文件解析及 46 个任务注册检查。
- 合成存档完成 CPU PPO 更新、删除来源文件后续训和 MuJoCo 加载。真实 MuJoCo CPU 配合合成权重跑通两个起点各 16 个短试次，验证脚本链路。没有本地 V3.2 实验目录，未启动 Isaac Sim、GPU 训练或真实模型评测。实际手膝转化、恢复率和速度扰动的仿真表现待服务器验证。
