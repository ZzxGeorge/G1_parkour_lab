# G1 Parkour · Stage 3 V3.2 开发任务书

**从已训练好的 V3.1 完整 PPO checkpoint 微调，改善高速直行和前进转弯时的稳定性，同时保留上台、下台和动作中换令的能力。**

在 `ZzxGeorge/G1_parkour_lab` 原仓库新增独立任务。参考 `docs/composable_parkour/G1_Stage3A/Stage3_V31_Development.md` 和当前 V3.1 代码。本文核对的基线提交为 `8bffee9d43b9958633ba4dbd2c6925c656ff8cb0`，实际开发沿用本地已有改动。

## 1. 本轮范围

MuJoCo 中，V3.1 的 UP、DOWN 已能在启动后继续完成动作。主要问题是高速行走、按住 W 再按 Q/E 或连续左右转弯时身体晃动、脚步不稳，严重时摔倒。先改指令覆盖、连续运动时长和 Walk BC，保留现有物理奖励。

| 项目 | V3.2 |
|---|---|
| Gym 任务 | `Instinct-Composable-Stage3-V32-PPO-995D-G1-v0` |
| 实验目录 | `logs/instinct_rl/g1_composable_stage3_v32_ppo_995d/` |
| 存档标识 | `stage3_v32_version=1`，单独记录 V3.1 来源路径和原迭代数 |
| 训练起点 | 已完成 Critic 预热、包含冻结成功回放池的 V3.1 完整模型 |
| 首轮预算 | 单张 4090 / L40，2048 环境，新增 500 轮，按结果可再续 500 轮 |
| 保持 | 单 Actor、995D 输入、527 点真实相对高程图、5 帧本体历史、29 维动作、50 Hz、action scale 1.0 |
| 训练地形 | 固定 3 m × 3 m，Climb58 原高约 0.585843 m。长宽变化只用于 MuJoCo 评测 |

复用 V3.1 的 PPO、AMP、Fusion 奖励、上台边缘跟踪、成功回放、上下台课程及 CORE 逻辑。保持原动作、固定时钟、触发方式、动作中指令扰动和恢复判据。保留所有原有任务、旧 checkpoint 和播放器默认行为。不要引入镜像、EREM、PREPARE、额外进度奖励、新的摔倒判据或指令平滑。

## 2. 从 V3.1 微调与 V3.2 续训

### 两个入口

- **首次微调**用 `--finetune_from_v31 /绝对路径/model_N.pt`，创建 V3.2 新运行，从本地迭代 0 计数。`--max_iterations 500` 表示新增 500 轮。跳过 Stage 2 学生初始化与重复预热，第一轮就更新 Actor。
- **断点续训**用现有 `--resume --load_run ... --checkpoint ...` 加载 V3.2 自己的存档，恢复 V3.2 配置、迭代数、课程、优化器和选模状态。此时无需再次提供 V3.1 路径。
- 微调入口与 `--resume`、`--init_checkpoint` 互斥。微调时忽略 Stage 2 的默认路径及环境变量回退。路径由训练者指定，不能自动选用旧 V3、Stage 2 或任意最新模型。

### 首次微调的状态处理

| 内容 | 处理方式 |
|---|---|
| Actor、编码器、探索 std、Critic | 完整继承。保留 PPO 优化器动量，沿用 V3.1 的 PPO 参数，默认固定学习率 3e-5、每轮 24 步、3 epochs × 4 minibatches |
| 归一化器 | 恢复 policy 和 critic RMS。保持 policy RMS 冻结，critic RMS 延续原更新方式 |
| 两个冻结教师 | 恢复 `action_keep_reference` 内的原 Stage 2 教师和 RMS，以及 `fusion_teacher` 和 RMS。不能拿 V3.1 当前 Actor 重新充当任一教师 |
| AMP | 继承 `fusion_contract`、原奖励表、判别器及其归一化统计、判别器优化器。继续使用匹配的 Fusion manifest。AMP 负样本池和在线历史重新建立 |
| 成功回放 | 恢复 `successful_motion_replay` 的观测、标签、时刻、容量、计数与冻结状态。沿用分层采样，默认每 minibatch 256 条，权重 0.25。无需重新收集。若输入缺失有效回放，明确提示选择完整的预热后存档 |
| 课程与选模 | 继承 UP、DOWN 当前 level，清空半截统计窗口、近期统计与旧 best 成绩。保留可用的 gait baseline，若缺失则用前 50 轮重建，避免跳过预热后 `best_balanced` 永远无法启用 |
| 环境与缓存 | 用新分组重建固定行索引、各环境掩码、rollout、指令时钟和临时缓存。加载课程后再 reset，确保首批采样就使用正确等级 |

**配置覆盖是本次迁移的关键。** 在 `gym.make` 之前读取 V3.1 中需要保留的技能参数和 Fusion 奖励表，随后应用 V3.2 的环境、指令、BC 设置和显式覆盖。不要让旧 `joint_config` 在建场景时或算法 `load_state_dict` 时将新配置写回。将分组同步到 mirror motion buffer。加载优化器后以最终学习率同步 param groups 和预热模块缓存。新增命令分布、时长、序列概率和 BC 分档都要保存在 V3.2 checkpoint 中。

启动时简要打印来源、实际三组数量、学习率、预热状态、UP/DOWN level、回放池大小及冻结状态。复用 V3.1 的选模文件，建议每 100 轮保存一个周期模型，保留最终模型。

## 3. 环境比例与回合时长

| 固定训练组 | V3.1 | V3.2 | 2048 环境下预期数量 |
|---|---:|---:|---:|
| LOCO | 35% | 40% | 820 |
| UP | 30% | 30% | 614 |
| DOWN | 35% | 30% | 614 |

沿用 `fixed_groups` 和分组优势归一化。LOCO、UP、DOWN 按环境编号固定。UP、DOWN 的接近和恢复后行走始终属于各自训练组。

| LOCO 子类型 | 每次 reset 时的抽取概率 | 回合上限 | 换令方式 |
|---|---:|---:|---|
| Ground | 50% | **16 s / 800 步** | 普通指令 2–5 s，可重复进入序列 |
| Platform | 25% | 8 s / 400 步 | 保留台面 0.8–1.3 s 换令和边缘安全限制 |
| Edge | 25% | 8 s / 400 步 | 保留停车、沿边移动、原地转向和远离边缘 |

UP 仍为 10 s，DOWN 仍为 9 s。继续使用原有恢复后窗口。默认 UP CORE 期限仍为 2.66 + 0.50 s。每次局部 reset 根据新抽中的子类型重设对应 `deadline`，包括从 Ground 切回 8 秒的情况。同步环境总时间上限与 Critic 的剩余时间观测。

50/25/25 是复位概率。无提前结束时，三类约占 LOCO 训练步的 2/3、1/6、1/6。按实发步数记录实际比例，不要再将 Ground 的复位概率提高到 60%。

## 4. V3.2 专用指令采样

### 4.1 普通指令

以下比例只针对普通抽样事件。Ground 直接执行，Platform 用于生成候选指令后再按原逻辑做台面规划和边缘限速。Edge 和 UP/DOWN 继续使用各自原有指令逻辑。

| 类别 | 概率 | 采样规则 |
|---|---:|---|
| Stand | 10% | 三轴为 0 |
| Forward | 20% | 见下方分层，vy 和 ωz 为 0 |
| Pivot | 10% | 保留纯转向 |
| Adjust | 5% | 保留 Fusion 小幅调整 |
| Mixed | 15% | 延续三轴联合随机采样，使用新前进上限 |
| Backward | 10% | 保留 Fusion 后退分布 |
| Side Left | 5% | 保留 Fusion 左移分布 |
| Side Right | 5% | 保留 Fusion 右移分布 |
| **Forward-Turn** | **20%** | 专门覆盖 W+Q、W+E |

**LOCO 分量范围**为 vx ∈ [−0.7, 1.2] m/s、vy ∈ [−0.7, 0.7] m/s、ωz ∈ [−1.57, 1.57] rad/s。1.2 限制正向分量。同步处理普通抽样、序列、台面从边缘系投回身体坐标后的限幅，以及 V3.2 的 MuJoCo 滑动条和 headless 命令范围。台面保留等比例缩放以维持安全方向。UP/DOWN 速度课程继续使用原来的 0.6–0.9、0.5–1.0、0.4–1.2 m/s。

**Forward 类别内部**按下表抽样。

| vx（m/s） | 条件概率 |
|---|---:|
| 均匀 0.11–0.5 | 15% |
| 均匀 0.5–0.8 | 20% |
| 均匀 0.8–1.0 | 25% |
| 均匀 1.0–1.2 | 30% |
| 在 0.8、1.0、1.2 三个值中等概率选择 | 10% |

**Forward-Turn 类别内部**固定 vy = 0，左右转向各半。50% 为一般转弯，vx 均匀取 0.4–1.2，|ωz| 均匀取 0.35–1.57。另 50% 为高速转弯，vx 均匀取 0.8–1.2，|ωz| 均匀取 0.6–1.2。单位分别为 m/s 和 rad/s。

保留 Fusion 旧组编号 0–7，新组可追加为 8。同步新任务的类别表、概率校验、站立比例和统计。旧逻辑中的 `group >= 5`、`kind >= 6` 要改为对后退、左右移的显式判断，避免误改新组速度或符号。将变化限定在 V3.2 路线。

### 4.2 Ground 可重复连续指令序列

下列重复概率、序列之间的比例和 D/E 时长是首轮建议值，全部配置化。

1. Ground reset 时以 **25%** 概率启动序列，其余抽普通指令。
2. 每次普通指令到期或完整序列结束时，以 **10%** 概率再次启动序列，否则抽一条普通指令。允许序列紧接序列，同一回合可重复多次。
3. 序列内部只按段推进，每段末尾不重抽整套序列。切换时保留机器人状态、动作历史和 AMP 历史，指令直接切换。只在真实 reset 时清除对应环境的旧序列。
4. 先抽取整套段长，按 50 Hz 整数步计时。若剩余时间不足以完整执行所选序列，本次回退为普通指令，不延长回合。保留正常失败终止。
5. 只有 Ground 可启动序列。Platform、Edge、UP、DOWN 在首次发令和后续换令时都不应被序列覆盖。

| 序列 | 被选中的条件概率 | 各段顺序 |
|---|---:|---|
| A | 15% | 站立 → 后退 → 停顿 → 侧移 |
| B | 15% | 站立 → 前进 → 停顿 → 后退 → 停止 |
| C | 10% | 站立 → 侧移 → 反向侧移 → 原地转向 → 前进 |
| D | 30% | 直行 → 边走边转 → 直行 |
| E | 30% | 直行 → 边走边转 → 不停步反向转弯 → 直行 |

A/B/C 复用原 Fusion 的分段时长、速度和左右随机化。D/E 每段独立取 1.5–2.5 s。整套只抽一次 vx ∈ [0.8, 1.2]、|ωz| ∈ [0.6, 1.2] 和首转方向，左右等概率。全程 vy = 0，直行段 ωz = 0，E 的第二次转向只翻转 ωz 符号。模拟按住 W 时按下、松开或反向切换 Q/E。

## 5. 按场景降低 Walk BC

仅调整冻结 Fusion 教师的动作模仿强度。沿用 V3.1 的 Walk 有效掩码和虚拟支撑面输入，不改变 AMP gate、Fusion 物理奖励或 CORE 监督。以**决策当拍实际发送、归一化前**的命令和固定环境组确定系数，保证 minibatch 打乱和自动 reset 后仍然对齐。

| 优先级 | 有效 Walk 样本 | 系数 |
|---|---|---:|
| 1 | UP/DOWN 接近、取消或恢复后的有效行走帧 | 1.0 |
| 2 | LOCO 三轴零指令站立 | 1.0 |
| 3 | LOCO 高速直行或前进转向，含 Mixed 和 D/E 中满足条件的帧 | 0.25 |
| 4 | 其他 LOCO，有普通行走、后退、侧移和原地转向 | 0.5 |

首轮将高速定义为 vx ≥ 1.0，前进转向定义为 vx ≥ 0.4 且 |ωz| ≥ 0.35，任一满足即取 0.25。阈值和系数可配。保留将所有有效帧系数设为 1.0 的消融方式。

设 m 为原有有效掩码，w 为上表系数，e 为 29 维动作均值与教师动作的逐样本 MSE。计算方式为

```python
loss_walk = (m * w * e).sum() / m.sum().clamp_min(1)
```

分母使用原有效样本数。现有 `keep_losses` 会除以传入掩码之和，直接传 `m*w` 会改变降权效果。保留全局 Walk 系数 1.0，替换原 Walk 损失，避免重复加权。默认总损失如下。

```text
L = L_PPO + L_walk + 0.50 L_up + 0.25 L_down + 0.25 L_replay
```

保留 UP/DOWN 独立有效样本平均、原始 Stage 2 教师、在线 BC 可信判定、边缘跟踪和冻结回放。无需增加任何 Actor 输入。

## 6. MuJoCo 同条件对照

扩展 `scripts/sim2sim/play_height_995.py` 和相关模块，让 V3.1、V3.2 能在**同一场景和同一指令**下对比。继续使用单 Actor 和 policy RMS，保留滑动条、键盘和原有重置方式，不增加人工切换或指令锁定。

- 增加独立的 `--spawn flat` 无箱平地模式。物理碰撞和 527 点扫描中都不出现箱体，便于持续高速行走。保留 `ground` 箱前和 `platform` 台上模式。
- 支持自定义箱体长、宽、中心 XY 和机器人初始朝向，默认 3×3 m、中心 (0, 0)、朝向 0°。默认沿世界 X 为长、Y 为宽。物理模型、扫描、出生点和复位共用实际几何。支持从上方起步朝向侧边，或上台后自行转向 90° 从侧边下台。
- 加入可复现的尺寸列表或带种子的随机评测，按回合切换并显示实际尺寸。至少覆盖 3×3、6×2.5、2.5×6、10×10、3×1.8、1.8×3 m。短平台单独记录上台恢复和后续出界。Stage 2 曾见多种尺寸，报告中区分 V3.2 训练外尺寸与全流程未见尺寸。
- 保留单条 headless 命令，增加可重复的平地指令序列对照。建议跑 0.8、1.0、1.2 m/s 直行，以及保持 vx = 1.0 或 1.2、vy = 0，每段 2 s 依次执行 ωz = 0、+1、−1、0 rad/s，再左右互换。记录跌倒、速度误差、躯干倾角和脚底滑动。对比时两版使用相同的指令、初始状态和摩擦系数。

## 7. 日志、验收与交付

保留 V3.1 日志和课程监控。在 `V32/` 下增加少量能直接判断改动是否有效的统计。

- **指令覆盖**。分开记录普通抽样事件比例和实际执行步占比。记录每套序列启动、完成次数，Ground 回合内至少启动两套的比例，每千步转弯切换次数，三类 LOCO 的真实步数和回合时长。
- **稳定性**。平地分别看普通直行、高速直行、前进转向。按实际命令区分进入或反转后前 0.5 s 与持续转弯，记录样本数、平移与偏航跟踪误差、躯干倾角、支撑脚滑动和跌倒次数。跌倒按暴露时长或测试次数归一，避免 16 秒与 8 秒直接比较回合跌倒率。
- **监督和技能保持**。分档记录有效 Walk 样本数、原始 MSE、加权损失。继续看 UP/DOWN natural 恢复率与完整成功率、UP CORE 超时率及 replay MSE。补充 DOWN 落地恢复后的支撑失败和指令响应失败统计，复用 UP 的恢复后评测口径。只改 LOCO 也要确认越障能力是否退化。

完成聚焦的 CPU 测试即可。优先验证以下四项。

1. 用已有合成存档测试扩展 V3.1 → V3.2 → V3.2 resume。首次更新前同一输入的确定性动作一致，原教师和回放内容保留，无重复预热，新组比及参数在加载后仍生效。
2. 用固定种子检查普通分布、限速、D/E 符号和换段。强制连抽两个能放下的序列，验证同回合重复触发。检查局部 reset 下 16↔8 秒切换、非 Ground 不受序列污染。
3. 用手算小样本检查 Walk BC 分母、零有效帧、四档权重、UP/DOWN 和 Replay 损失未受影响。
4. 验证 MuJoCo 旧版加载、平地无箱、矩形几何和高程图一致，V3.2 任务可注册。无真实权重或仿真依赖时注明未验证项。

建议按下表查找实现入口。共享逻辑尽量复用，新行为通过 V3.2 配置或子类启用。

| 模块 | 现有实现 |
|---|---|
| 微调与版本 | `scripts/instinct_rl/train.py`、`joint_config.py`、`on_policy_runner.py`、`composable_joint_ppo.py`、`composable_v31_ppo.py` |
| 配置与场景 | `composable_v31_cfg.py`、`instinct_rl_composable_v31_cfg.py`、`composable_transition_cfg.py`、`transition_sampling.py`、`transition_stage3.py` |
| 命令、损失和统计 | `amp_commands.py`、`fusion_commands.py`、`composable_velocity.py`、`v3_stage3.py`、`joint_learner.py`、`joint_gait.py` |
| MuJoCo | `scripts/sim2sim/` 下的 `play_height_995.py`、`height_robot.py`、`policy.py`、`keyboard.py` 与共享播放器 |

交付代码和 `docs/composable_parkour/G1_Stage3A/Stage3_V32_Development.md`。列出实际参数、微调/续训/MuJoCo 对照命令、测试结果及未验证项。此次只完成开发与轻量测试，不启动正式训练。

## 8. 预期命令接口

以下为开发完成后应支持的接口，在仓库根目录执行。输入实际模型路径，不预设 V3.1 的最佳轮数。

### 首次从 V3.1 微调

```bash
TASK=Instinct-Composable-Stage3-V32-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
read -r -p 'V3.1 完整 checkpoint 绝对路径 > ' V31_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v31 "$V31_CKPT" --max_iterations 500 --logger wandb
```

### 从 V3.2 再续 500 轮

```bash
TASK=Instinct-Composable-Stage3-V32-PPO-995D-G1-v0
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
read -r -p 'V3.2 完整 checkpoint 绝对路径 > ' V32_CKPT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$V32_CKPT")" \
  --checkpoint "$(basename "$V32_CKPT")" --max_iterations 500 --logger wandb
```

### MuJoCo 示例

```bash
read -r -p '用于回放的 V3.1 或 V3.2 checkpoint > ' MODEL
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn flat --speed 1.2 --yaw-rate 1.0
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn ground --platform-length 6 --platform-width 2.5 \
  --platform-center 0 0 --spawn-yaw-deg 0 --speed 0.8
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn platform --platform-length 6 --platform-width 2.5 --spawn-yaw-deg 90
```
