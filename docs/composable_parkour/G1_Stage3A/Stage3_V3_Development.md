# G1 Composable Parkour · Stage 3 V3 开发记录

[开发任务书](G1_Stage3_V3_Codex.md) · 基于 Joint 修订版 `5d36433`。V3 从 Stage 2 学生直接初始化。新任务为 `Instinct-Composable-Stage3-V3-PPO-995D-G1-v0`，运行目录为 `logs/instinct_rl/g1_composable_stage3_v3_ppo_995d/`。旧版 Stage 3A、Joint 及更早训练任务保留各自入口和权重格式。

## 服务器使用

在已激活 Isaac Lab 环境的仓库根目录执行。首训选择 Stage 2 Composable 995D 学生文件。默认单卡 2048 环境，3000 轮含 300 轮 Critic 预热，每 250 轮存档。

```bash
TASK=Instinct-Composable-Stage3-V3-PPO-995D-G1-v0
read -r -p 'Stage 2 学生模型路径 > ' STUDENT
export STAGE3A_FUSION_CHECKPOINT="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp_fusion/20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --init_checkpoint "$STUDENT" --max_iterations 3000
```

从 V3 周期权重追加 1000 轮。训练入口在建场景前恢复 V3 的指令、跟踪、奖励表和课程配置。沿用原冻结锚点、归一化器、PPO、判别器及优化器、预热进度和选模基准。负样本池及物理回合重新开始。使用独立标识 `stage3_v3_version=1`，旧 Joint 文件不可直接续训 V3。

```bash
TASK=Instinct-Composable-Stage3-V3-PPO-995D-G1-v0
read -r -p 'Stage 3 V3 模型绝对路径 > ' MODEL
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$MODEL")" \
  --checkpoint "$(basename "$MODEL")" --max_iterations 1000
```

MuJoCo 回放可选具体文件或运行目录。目录取最新周期模型，两个选优文件 `best_natural.pt` 和 `best_balanced.pt` 请直接指定文件。省略 `--checkpoint` 可用菜单选择。

```bash
read -r -p 'V3 模型文件或运行目录 > ' MODEL
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn ground --speed 0.8
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn platform --speed 0.8
```

G / T 切换起点，R 复位，WASD 平移，QE 转向，空格停车，L 显示限速窗口。先在相近来步和速度下对比触发前后松键，再测试动作中切换后退、横移和转向。最后从地面连续执行上台、台面走停转、另一侧下台和落地续走。连续测试期间不按复位键。回放仅使用学生及 policy RMS，无模式、参考或指令干预。

## 模式和时序

- `composable_v3_cfg.py` 注册对应环境并复用原物理测量与控制。单 Actor 接收真实 527 点扫描、3 维实时指令及 465 维分项五帧历史，输出 29 维，50 Hz，动作缩放 1.0。Critic 保留特权信息。训练辅助通道 `v3_state` 仅传入场指令、来源和当前 CORE 标志。
- `v3_stage3.py` 在指令发布后、动作前判断目标边缘法向速度。机器人位于接近侧，距上台入口 ≤0.40 m 或下台出口 ≤0.20 m 且法向指令为正时锁定。停车后可在区内重新启动。方向由固定环境组给定。每个回合只允许一次启动，模式切换不重置物理、学生历史或 GAE。
- `v3_reference.py` 只索引 Climb58 原动作组 0 / 2，保留边缘坐标和支撑面修正。REF 初始化沿用约 44.4 / 250 源帧。CORE 从触发当拍独立计时，动作前 BC 对齐 k，动作后跟踪对齐 k+1，始终每步一个缓存下标。无入口搜索、镜像选择、变速、提前淡出或旧阶段奖励。

| 方向 | 60 Hz 目标窗口 | 50 Hz 缓存下标 | 实际源帧 | 最多计分步数 |
|---|---|---|---|---:|
| UP | 90–250 | 75–208 | 90–249.6 | 133 |
| DOWN | 290–350 | 34–83 | 290.8–349.6 | 49 |

起点取窗口内首个样本，终点取窗口内最后一个样本。首足承重和手膝卸载不重启时钟。尾帧最多计分一次，耗尽后停用跟踪和 Skill BC，继续 CORE 直至稳定恢复、失败或超时。原稳定判据保留，包括真实目标面支撑、辅助支撑卸载、骨盆高度、姿态、竖直速度和连续承重。下台仍要求受控越边，限速 1.65 m/s，最长腾空 0.34 s。

## 训练信号和指令

| 模式 | 环境与风格回报 | 动作监督 |
|---|---|---|
| LOCOMOTION | `0.70 dt R_Fusion + 0.30 × 4 dt m_AMP style` | 可靠步态使用冻结 Fusion，系数 1.0，实时指令和虚拟支撑面 |
| CORE | `dt (1.5 I S − 0.01 A − 2 J − 0.0005 P)` | 可信状态使用冻结 Stage 2，系数 0.25，仅把教师原始输入的三维指令替换为入场值，再过教师 RMS |

- 环境公共失败事件为跌倒或错边 −1。首次稳定恢复 +1，同拍失败优先。超时和完整成功无事件分。CORE 无跟速、AMP、里程碑、入口匹配和耗时奖励。A、J、P 分别为动作变化、关节越限、关节功率。两列 BC 在 minibatch 内按各自有效样本单独平均。
- 行走统一使用 Fusion checkpoint 的连续项，去掉前进量乘法。异常姿态、手膝或混合支撑关闭正收益、Walk BC 和 AMP，保留物理惩罚。CORE 和复位切断四帧窗口。恢复当拍结算 CORE，下一拍读取最新命令，直接恢复行走奖励，AMP 等到四个连续有效行走帧再计分。
- 七项跟踪使用原 Joint 归一化核。骨盆 x/z、投影重力、踝、腕、膝、关节角、骨盆法向与竖直速度权重依次为 0.15 / 0.15 / 0.20 / 0.15 / 0.10 / 0.20 / 0.05，每步最多 0.030。下台源帧 304–326 的 x/z 权重为 0.2 / 0.8，速度只评竖直方向。三种起步都可获得 Skill BC，边缘系骨盆三维误差须 <0.35 m，关节 RMSE <0.45 rad。失配只屏蔽当拍 BC。
- `v3_commands.py` 在复位预采样训练计划。接近时持续前进、停车、停后再走、撤回比例为 70/10/10/10%。CORE 保持、停止、后退、侧移、转向、多次换令比例为 40/25/10/10/10/5%。最早在启动下一拍换令。恢复时延续最后实际发出的指令，未发出的扰动不排队。训练后退速度 0.30 m/s，恢复后继续 0.30–0.45 s 再停车，侧移 0.40 m/s，转向 1 rad/s。部分计划在恢复后 0.55–0.80 s 再换令。参数集中在 `env.v3`。
- 固定组 LOCO / UP / DOWN 为 35/30/35%，分组优势归一化。上、下独立按 256 次 NATURAL 完整越障尝试、40% / 65% 升档。NATURAL / NEAR / REF 三级比例分别为 50/25/25、70/15/15、85/5/10。停车和纯撤回单列，停后再走计入越障尝试。预热不累计晋级窗口。PPO 沿用 Joint 的每轮 24 步、学习率 3e−5、3 × 4 更新、clip 0.15、γ 0.99、λ 0.95、熵系数 0.0005。
- `v3_metrics.py` 采用 1.2 s 恢复后窗口，恢复时转向用 1.8 s。完整成功要求无失败，末 0.5 s 内有效承重和实发指令达标占比分别至少一半。平移要求沿指令方向速度达到目标的一半，停车或纯转要求平移速度 ≤0.20 m/s。转向要求同向角速度达到目标一半，非转向要求偏航误差 ≤0.35 rad/s。短后退及中途换令按每步实发目标另行统计。这些是本版评测阈值，不向 Actor 添加奖励。

## 首轮观察与验证

- `Transition/{up,down}/last_window_success`、`level` 评估真实课程。`V3/{up,down}/approach/*` 分开看撤令误翻、摔倒、拒绝启动和停后再走。`command/*` 记录分配类别及实际施加率，`timing/*` 按实际首次换令所在的参考时长三等分统计。
- `V3/{up,down}/post/*` 看恢复后各指令的响应率、平移和偏航误差。`tracking/*`、`exhausted_rate`、`foot_to_stable_rate` 和 `foot_to_stable_s` 看覆盖、耗尽及首足承重到站稳。下台另看 `cross_speed_mps`、`controlled_rate`、`landing_vz_mps` 与 `long_flight_rate`。
- `composable_v3_ppo.py` 记录 `V3/bc/{natural,near,ref}/{valid_fraction,mse}`。预热后首轮及每 50 轮，在首个有可信 CORE 数据的 minibatch 记录 `V3/bc/grad_norm_ratio` 和 `grad_cosine`，比较加权 BC 与同批 PPO 策略梯度。探针不写入训练梯度。保留 `Critic/*`、`Fusion/*`、`Transition/gait/*` 和 `Transition/reward/final`。

CPU 通过 13 项 V3 用例和 22 项相关回归。验证实际 Climb58 缓存、指令采样、动作前后时序、真实落脚与恢复条件、课程分母、两列 BC、梯度探针、合成 checkpoint 续训和 MuJoCo 加载器动作一致性。仓库检查识别 43 个任务，Runner 配置验证通过。尚未启动 Isaac Sim、真实模型 MuJoCo 回放或正式训练。云端权重兼容性、单卡吞吐和连续越障效果待实测。
