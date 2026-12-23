# G1 Stage 1A · Fusion 原地转向与侧移微调

**给本地 Codex 的执行任务**　以当前 Fusion checkpoint 为起点，改善承重脚贴地旋拧、侧向拖步和换脚不明显。保留现有自然前进、后退和稳定站立。直接实现并测试，交付可选的奖励配置、前后对比工具和续训命令。

**路线决定**　继续使用 Fusion。本任务取代此前迁移 Legged Lab 的计划。若工作区已有相关代码或用户改动，原样保留，不清理、不回滚。不要自动启动正式续训、提交或推送。

## 1. 这次改什么

首轮只加两项训练信号，另把现有防双脚腾空规则覆盖到纯转向。默认关闭，建议在 `scripts/instinct_rl/train.py` 增加仅供 `Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0` 使用的 `--fusion_step_tune`。原任务 ID、原 CLI 和默认配置保留。保持 368 维 Actor、99 维 Critic、29 维动作、scale 1.0、Rev10 BeyondMimic 执行器、50 Hz 及原有双库、AMP、采样、指令、RSI、PPO 与归一化。不要迁移新框架、改动作风格数据或重训基础策略。

| 新增项 | 初始权重 | 生效条件 |
|---|---:|---|
| `loaded_foot_spin` | −0.12 | 原地转向或纯侧移时，只针对正在承重的脚，抑制垂直轴旋拧 |
| `moving_swing_clearance` | +0.20 | 同一指令范围内，真实单支撑、另一只脚离地并移动或改变朝向 |
| `turn_flight` | −1.00 | 只补纯转向的双脚持续腾空，沿用现有 0.06 s 规则 |

这些数值是拟议的微调初值。奖励函数均返回未加权的 `[N]` 张量，RewardManager 乘权重及 `dt=0.02`，Fusion 再按现有 `task_weight=0.70` 混合。禁止重复缩放。保留 `feet_slide=-0.30`、`foot_clearance=-1.0`、其原始 0.10 m 参数、`foot_clearance_reward=0` 及其余项。首轮不调髋动作惩罚或全局跟踪权重，不固定步频、先迈哪只脚或步长。

## 2. 源码检查与离线依据

对照[仓库快照 0219f80](https://github.com/ZzxGeorge/G1_parkour_lab/tree/0219f80f3e19d92427f68717f628c8592dfca2a3)。先记录本地 HEAD、改动和原训练奖励表，按本地实际版本定位同名功能。以下文件以 `source/instinctlab/instinctlab/tasks/locomotion/` 为根。

- [config/g1/omni_loco_amp_fusion_env_cfg.py](https://github.com/ZzxGeorge/G1_parkour_lab/blob/0219f80f3e19d92427f68717f628c8592dfca2a3/source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_amp_fusion_env_cfg.py) 中正向单支撑净空奖励已关闭。旧 `mdp/amp_rewards.py::feet_slide` 取近三次接触力模长最大值超过 1 N 的踝部质心水平速度之和。
- [mdp/fusion_rewards.py](https://github.com/ZzxGeorge/G1_parkour_lab/blob/0219f80f3e19d92427f68717f628c8592dfca2a3/source/instinctlab/instinctlab/tasks/locomotion/mdp/fusion_rewards.py) 的 `feet_clearance` 对转向指令也生效，但只按单个足底测点水平速度惩罚高度偏差。以 Rev10 左脚平放、绕局部 `(0.04, 0, −0.035)` 的竖直轴以 1 rad/s 转动为例，该点速度为零，质心速度仅约 0.0135 m/s，原 `feet_slide` 单脚加权代价约 0.00405。前后碰撞球心的水平速度却约 0.085–0.093 m/s。这说明存在漏检可能，尚未测量实际策略受力。
- 现有 `flight_low_speed` 要求平移指令模长为 0.10–0.75 m/s 且偏航指令绝对值小于 0.35 rad/s。纯转向不在范围内。侧移已经有保护，不重复处罚。

**高度参考的计算口径**　读取 [Fusion v1 缓存](https://github.com/ZzxGeorge/G1_parkour_lab/tree/0219f80f3e19d92427f68717f628c8592dfca2a3/data/amp_fusion/v1) 中保留的 MotionDecode 片段。用 Rev10 URDF 和每帧姿态做正运动学，按当前足底测点算两脚高度差绝对值。每段先取时间维 P95，再在同类片段间取中位数。侧向组 `vy_only` 48 段约 **5.21 cm**，转向组 `wz_only` 31 段约 **4.86 cm**。分组依原始选段标签，未按力传感器筛选。该数值只帮助选择奖励饱和区间，不能解释为每步必须抬高 5 cm，也不能替代真实接触评测。

## 3. 实现细节

### 3.1 指令门控与足部信号

奖励在当前控制步计算，读取当步生效的 `base_velocity`。训练和评测遵循同一判定。阈值开放为配置，以下为起点。

```python
turn = (norm_xy(cmd) <= 0.08) & (abs(wz_cmd) >= 0.35)
side = (abs(vx_cmd) <= 0.08) & (abs(vy_cmd) >= 0.15) & (abs(wz_cmd) <= 0.20)
active = turn | side
```

- 用两组独立的 `_feet("robot")`、`_feet("contact_forces")`，均按左、右 `ankle_roll_link` 名称解析，各项单独创建配置。传感器索引可能不同于机器人 body 索引。
- 用当前 `net_forces_w[..., 2]` 的正向垂直分量 Fz，配合 `current_air_time` 与 `current_contact_time`。脚角速度取 `body_link_vel_w[..., 5]`，即世界系角速度的 Z 分量。该量是承重旋拧的代理指标。不要使用 ankle_roll 关节速度、根角速度或脚相对骨盆的角速度替代。
- 复用现有足底测点几何。令 r 为脚局部 `(0.04, 0, −0.035)` 旋转到世界的偏移，`p_site=p_link+r`，`v_site=v_link+ω_link×r`。注意使用链接原点线速度，避免质心重复补偿。原奖励的计算结果必须保持不变。向量化实现，不逐环境循环，不在每步拷贝 CPU 常量。

### 3.2 承重脚旋拧代价

```python
# [N, 2]，脚轻触时逐渐减弱，离地不罚
load = clamp((Fz - 10.0) / 60.0, 0.0, 1.0)
excess = relu(abs(foot_omega_z_world) - 0.15)
cost_spin = active * clamp(sum_feet(load * excess), 0.0, 1.6)
```

权重 −0.12。0.15 rad/s 死区允许轻微调整。以每脚 1 rad/s 为例，单脚充分承重的加权代价为 0.102，双脚同时旋拧封顶 0.192，均为乘 dt 前。脚离地改朝向不受罚。额外记录未截断的原始旋拧量，检查是否转成短促大幅扭脚。首轮不全局提高足滑惩罚。

### 3.3 单支撑摆脚奖励

仅当一脚明确支撑且另一脚确实离地时计分。用足底测点相对支撑脚的高度差给出柔和奖励，鼓励在空中完成换向。这里的 4.5 cm 是正奖励开始饱和的高度差，原 10 cm 移动净空代价依旧存在。

```python
# 每脚独立，other(x) 只交换左右脚轴
support = (Fz > 30.0) & (contact_time >= 0.04)
swing = (Fz < 5.0) & (contact_time == 0.0) & (air_time >= 0.04)
valid_swing = swing & other(support)
h = site_z - other(site_z)
lift = clamp((h - 0.01) / (0.045 - 0.01), 0.0, 1.0)
speed = sqrt(sum_xy(site_vxy**2) + (0.08 * foot_omega_z_world)**2)
motion = tanh(speed / 0.25)
window = clamp((0.45 - air_time) / 0.15, 0.0, 1.0)

# 转向看实际根部世界 Z 角速度，侧移看去 yaw 后的侧向速度
target = where(turn, wz_cmd, vy_cmd)
actual = where(turn, root_omega_z_world, root_vy_yaw_frame)
progress = clamp(sign(target) * actual / maximum(0.5 * abs(target), 0.05), 0.0, 1.0)
bonus = active * progress * sum_feet(valid_swing * lift * motion * window)
```

权重 +0.20。上式为张量伪代码，`maximum` 对分母设下限，避免非激活行除零。双支撑、双脚腾空、逆向、没有运动进展、单脚长时间悬空均无持续收益。转向时允许摆脚主要改变朝向。记录左右各自有效摆动时间和落地次数，检查是否仅一脚重复蹭动。不要同时启用旧全局正奖励。

### 3.4 防止重新学成双脚跳

`turn_flight = turn & (air_time > 0.06).all(dim=1)`，转成浮点，权重 −1.00。仅补纯转向。低速侧移继续使用原 `flight_low_speed`。不奖励延长腾空或快速重复落地。保留原低速条件和其配置记录。

## 4. 接入与续训

1. 在 `mdp/fusion_rewards.py` 添加有独立测试的函数。将配置工厂放在 Fusion 专属模块。训练入口在 Hydra 解析后、`gym.make` 前，经 `--fusion_step_tune` 显式开启。只给这次训练的 env 实例增加三项，保留已有奖励和命令行覆盖。不改全局类、不挂默认零权重占位、不改原始类型的注册行为。若用独立配置子类，务必复制实例已经解析的字段。其余任务误用开关应明确报错。
2. 使用现有 `--resume` 机制。固定同一 checkpoint 的网络、优化器、AMP 判别器、归一化统计、命令课程、数据指纹及其余训练配置。不要降学习率或改动作噪声。读取旧模型的 `fusion_contract.rewards`，对比当前原始 Fusion 配置。如果旧模型来自更早的奖励版本，先列出已有差异，用同样覆盖值还原原模型奖励，避免把其他变更归因给本次微调。
3. 为新训练设置独立 `--run_name`、`--logroot`。检查 `params/fusion.yaml` 的 `resume_reward_changes` 与新 checkpoint 中的奖励表，预期只多三项及其参数。参数以可序列化标量或元组提供。再续训仍需传该开关，省略时说明会回到默认奖励。不要放宽非奖励兼容性检查。
4. 不改变默认 Play 行为。保留旧模型推理、旧评测 JSON 读取与旧检查脚本。记录新项在纯转向、侧移中的激活比例及均值，特别报告符合真实离地条件和获得摆脚正奖励的控制步占比。若启用后全零，先检查按脚映射、接触时钟和指令门控。

## 5. 同协议对比

以 `scripts/instinct_rl/eval_amp_fusion.py` 和 `amp_fusion_eval.py` 为起点。原评测的 `slip_mps` 只看脚平移。现有 `weak_direction_screen_pass` 不含纯转向，不能作为本次唯一结论。

- 在 trace 新增两脚世界 Z 角速度与足底点高度，形状均为 `[T,N,2]`，按需用 `--foot-diagnostics` 开关。继续沿用 50 Hz、`Fz>10 N` 及两帧确认、原 valid mask。严格剔除自动 reset 后的观测、失效样本和补齐时间。不带新字段的旧记录标记缺失，不能视为零。
- 同一个评测器复测微调前和微调后 checkpoint。两次都用 Fusion Play、相同 seed、32 副本、28 场景和相同动力学。比较 `protocol`、`commands_sha256`、`initial_state_sha256`、`dynamics_sha256` 及筛查配置。原 `--baseline-report` 专用于旧 AMP 对 Fusion，不要拿来比较两份 Fusion。提供轻量汇总命令或小脚本。
- 重点看 `turn_left`、`turn_right`（先站 2 s，后 ±1 rad/s 各 6 s），以及左右 0.3 / 0.5 m/s。同时报告左右 0.25 / 0.45 m/s。保留前进 0.5 / 1.0、后退 0.3 / 0.5、站立和连续换令回归。起步和剔除指令首秒后的稳态分开统计。

| 指标 | 定义与检查目的 |
|---|---|
| 承重脚旋拧 | 接触时两脚 `abs(ωz)` 的条件均值、P90，另报左右脚。采用原始角速度，不用训练死区和截断 |
| 每转 1 rad 的累计擦转角 | 在同一有效区间求 `Σ_t Σ_i contact_i · abs(ωz_i) · dt / abs(Δyaw_root)`，根朝向先 unwrap。只比较方向正确且转角足够的完整回合，未完成单列为失败，不能让停转显得优秀 |
| 有效换脚 | 每脚从离地到再次接触为一整段，连续离地 ≥0.06 s、有对侧支撑、同一摆动段足底高度差峰值 ≥0.02 m。记录每侧次数、左右交替占比和峰值中位数。同步落地另计。无完整事件时次数为 0，峰值为空 |
| 运动质量 | 转向稳态有符号角速度、wz RMSE、实际转角和漂移。侧移有符号速度、原成功率与足滑。均附单/双支撑、双脚腾空、同步落地、跌倒及无效比例 |

**选择 checkpoint 的顺序**　先确认没有用速度下降、原地不动或跳步换得低滑移，再比较承重脚旋拧和有效换脚。作为首轮筛查，将“转角足够”定义为沿指令净转角至少达到该区间目标的 70%。若基线能正常转向，建议两侧稳态沿令角速度至少达到目标 80%，且相对基线降幅不超过 10%。在此前提下，目标是左右转向的接触旋拧均值各下降约 20% 以上，双脚都有有效落地，侧移拖脚减少，前后走和站立无明显回退。上述数字用于挑选回放和初筛，未经过实训验证。原模型若转向本身跟踪不足，优先恢复跟踪，报告各项原始值。

## 6. 验收及运行示例

- CPU 单测覆盖左右对称、零指令与前后走完全不加分、双支撑扭脚、同速度的离地摆脚不受扭转惩罚、足底点静止但脚仍旋转、悬脚不动、换脚改变朝向、双脚同时腾空、混合环境索引和全程有限值。充分承重单脚 1 rad/s 时应返回未加权 0.85，双脚各 1 rad/s 返回截断后 1.6。两者均只加一次权重和 dt。
- 保持 `python scripts/check_repo.py`、`python -B -m unittest discover -s scripts/tests` 与 `python scripts/instinct_rl/check_amp_fusion_configs.py --headless` 原断言。另测开关前后两次建配置互不污染、旧断点可续训、再存再载及新 trace 兼容性。
- 有 Isaac Lab 和 GPU 时，用独立临时目录以 32 环境短跑原配置 20 轮，再带开关续 2 轮，验证 step、reward diff、日志、模型与评测。可另以 2 副本检查评测数据流。缺少仿真时跑实际可用测试，明确列出未执行项。不要从短训结果声称步态改善。
- 输出修改清单、测试报告和可复制命令。正式训练由用户启动。**先用已有最自然的 Fusion checkpoint 追加 500 轮**，原并行量与 seed 优先。检查 500 轮结果，若跟踪保持且擦转有改善，再考虑追加 500 轮。若压低了转速，下一次从同一原始断点把旋拧权重改为 −0.08 单独验证，不同时改其他项。

以下为开关实现后的命令示例。请用实际代码核验写入简短使用说明。已在仓库根目录、激活原训练环境，`CKPT` 指向原始 Fusion 的 `model_*.pt`，保留同级 `params/agent.yaml`。例中默认 4096 环境、seed 42，按实际训练记录替换。若基线有额外覆盖参数需原样带上。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
TRAIN=Instinct-Unified-OmniLoco-AMP-Fusion-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-Fusion-G1-Play-v0
: "${CKPT:?请先设置原 Fusion checkpoint 路径}"
CKPT="$(realpath -e -- "$CKPT")"
RUN="$(dirname "$CKPT")"
test -s "$RUN/params/agent.yaml"
RUN_PATTERN="$(python -c 'import pathlib,re,sys; p=pathlib.Path(sys.argv[1]); print(p.parent / (re.escape(p.name)+"$"))' "$RUN")"
MODEL_PATTERN="$(python -c 'import pathlib,re,sys; print(re.escape(pathlib.Path(sys.argv[1]).name)+"$")' "$CKPT")"
mkdir -p logs
OUT="$(mktemp -d "$PWD/logs/fusion_steps.XXXXXXXX")"
printf 'Output %s\n' "$OUT"

python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$PLAY" \
  --checkpoint "$CKPT" --replicas 32 --seed 42 --foot-diagnostics \
  --output "$OUT/before.json" --trace "$OUT/before.npz"

bash train.sh --task "$TRAIN" --headless --num_envs 4096 --resume \
  --load_run "$RUN_PATTERN" --checkpoint "$MODEL_PATTERN" \
  --max_iterations 500 --seed 42 --run_name fusion_step_tune \
  --logroot "$OUT/train" --fusion_step_tune

# 明确选择本次短续训的最终权重，避免从其他实验误选模型
find "$OUT/train" -name 'model_*.pt' -print | sort -V
read -r -p '本次续训 checkpoint 路径 > ' NEW_CKPT
python scripts/instinct_rl/eval_amp_fusion.py --headless --task "$PLAY" \
  --checkpoint "$NEW_CKPT" --replicas 32 --seed 42 --foot-diagnostics \
  --output "$OUT/after.json" --trace "$OUT/after.npz"
```

本次只要验证当前 Fusion 能否在维持任务跟踪的前提下学会抬脚转向和侧移。若仍有问题，报告是承重旋转、平移拖脚、单侧重复落地、抬脚不足还是转速下降，再决定下一轮只改哪一个量。

