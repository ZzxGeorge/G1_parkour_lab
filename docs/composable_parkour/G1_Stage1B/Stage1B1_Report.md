# G1 Composable Parkour · Stage 1B.1 开发报告

2026-12-23 · 基于 `main@c2a4a10` · [任务书](../G1_Stage1B1/G1_Stage1B1_Climb58_Codex.md) · [Stage 1A 总结](../G1_Stage1A/G1_Stage1A_Summary.md) · [363 帧事件表](clip_02_events.csv)

**建议保留上台 0–270、下台 250–362，静止出发优先匹配 254–255 帧。** 上台从第 236 帧起具备几何释放条件。出口换到左边或右边、等待时间从 0.5 s 变成 3 s，均能独立定位下台参考。实际何时能卸手、双脚承重并释放跟踪，需用原 Climb58 教师完成三次回放。

## 1. 原片实测与分段

`climb_58_clip_02_retargeted.npz` 共 363 帧，60 Hz，源帧从 0 开始，区间含端点。上台 0–4.500 s，下台 4.167–6.033 s。两段共用原片，250–270 的重叠区保留调步和移重。逐帧表中距离在越过对应边缘前为正。每脚四个碰撞球任一球底投影在台内且距顶面 ≤2 cm 即记近台。腕、膝按 Rev10 碰撞网格顶点判断接近，`rubber_hand` 无独立碰撞体。骨盆速度由位置中心差分得到。

| 帧 | 原片观察 | 交接含义 |
|---|---|---|
| 102–197 | 左腕近台 102–163、170–177，右膝 114–174，左膝 147–155、157–197 | 物理回放检查手膝卸载 |
| 184 / 205 | 右、左脚首次近台。205 帧骨盆仅高出台面 0.466 m | 双脚近台时仍在深蹲 |
| 236–270 | 双脚近台、腕膝离开接触面、骨盆高 ≥0.68 m 且竖速绝对值 ≤0.35 m/s | `top_candidate` 供筛查，真实释放看受力 |
| 254 / 255 / 261 | 水平速率 0.077 / 0.087 / 0.225 m/s。255 帧高出台面 0.743 m，距出口 0.320 m | 前两帧适合低速起步，261 保留给移动中启动 |
| 313–326 | 右、左脚近台分别止于 313、314。315 右脚近壁。右腕 yaw 碰撞体在 313–315 距顶面约 5.5–7.2 cm，325–326 才进入 2 cm 范围 | 检查 313–327 腕力，尤其是双脚近地后 |
| 322–362 | 322 双脚近地，竖速 −2.393 m/s。329 骨盆降至 0.510 m，350 恢复到 0.750 m | `recovery_candidate` 为 343–362。保留落地后全部 0.67 s |

## 2. 如何运行

在仓库根目录执行。离线审计仅需 NumPy，默认在 `output/climb58/` 新建目录，生成原片及镜像事件表、`segments.json` 和 `audit.json`。MuJoCo 回放需要 PyTorch 和 MuJoCo，实测版本为 3.3.7。空格暂停，`[` / `]` 单帧，R 重播。加 `--headless` 可直接核对运动学。

```bash
python scripts/composable_parkour/inspect_climb58.py
python scripts/composable_parkour/replay_climb58.py --scene short
python scripts/composable_parkour/replay_climb58.py --scene up_only
python scripts/composable_parkour/replay_climb58.py --scene down_only --start-frame 255
python scripts/composable_parkour/replay_climb58.py --scene straight --part down
python scripts/composable_parkour/replay_climb58.py --scene left --part down --offset 0.35 --mirror --speed 0.5
python scripts/composable_parkour/replay_climb58.py --scene right --part down --headless
```

本机 Windows 已有 `pattern` 环境和仓库内的临时 MuJoCo 安装，可直接在 PowerShell 运行以下命令。

```powershell
conda activate pattern
$env:PYTHONPATH = "$PWD\tmp\mj_local;$env:PYTHONPATH"
python scripts/composable_parkour/replay_climb58.py --scene short --mirror --speed 0.5
```

**云端物理回放** 使用已配置的 Isaac Lab 环境。脚本优先读取 `STAGE2_CLIMB58_CHECKPOINT`，默认查找 [历史回放](../../climb58_play_collision/README.md) 的 `20261020_185603_g1ParkourClimb58Teacher/model_20000.pt` 和同实验目录的 clip_02 教师。也可用 `--checkpoint` 指定路径。

```bash
conda activate isaaclab
cd /root/gpufree-data/climb/instinct_xu
python scripts/composable_parkour/trace_climb58.py
```

自动运行 `Instinct-Perceptive-Parkour-Climb58-G1-Play-v0`，原短箱、原方向、448 维教师、单环境、seed 42、片头起播 3 次。结果在 `logs/composable_parkour/climb58/<时间戳>/`。

- `physics.npz` 保存自动复位前的受控机器人状态、参考秒数、有效位、箱体位姿及双踝、双膝和两侧腕 roll/pitch/yaw 共 10 个接触体的世界系净力。时间使用启动偏移加参考时钟。原教师预插值至 50 Hz，最后有效时间为 6.02 s，6.04 s 的耗尽步留在原始记录中。
- `contacts.csv` 将每个有效控制步与最近源帧并列。`ref_*` 是示范几何，`*_fz_n` 是实测竖向力。原传感器只有净力，模长 ≥10 N 时用 4 cm 内最近投影面推断顶面、侧壁或地面，无法归属记 `unknown`。
- `summary.json` 中 `earliest_release` 为三次共同通过的首个释放区间，`common_preparation` 为共同准备区间。`prepare_frames` 只列有实测样本的合格帧，可传给 `ClimbClock`。`overlap_probes` 给出 254、255、261 两侧的实测步，避免为 50 Hz 跳过的源帧插值接触力。检查每轮 `first_ground_load`、`recovery` 和 `recovered_at_tail`。若片尾仍未恢复，保留尾段并标为未确认。无共同窗口时查看 `ppo_gaps`，分别检查登顶稳定、出口对齐和落地缓冲。

初版承重判据为连续 3 个控制步满足同一支撑面每脚向上力 ≥30 N、合计 ≥160 N，任一腕膝净力模长 ≤15 N，且骨盆达到上表高度和竖速条件。落地计时从越过出口的脚首次在地面承重开始。可用 `python scripts/composable_parkour/trace_climb58.py --trace <目录>/physics.npz --steps 3 --min-foot-n 30` 重算并写入新目录。

## 3. 实现与验证

- [参考模块](../../../source/instinct_rl/instinct_rl/composable_parkour/) 复用 `TransitionMotion` 和 Rev10。`reference.py` 按箱体局部 Y 轴取前向 n，顶边坐标轴为 (n, z×n, z)。短箱长 0.712833 m、宽 1.043843 m、厚 0.660 m，台高 0.585843 m。上台固定入口，下台重绑出口，位置、朝向、世界系速度及身体点同步变换。`configure_box` 同步 Isaac 箱体和复位参数，`reset_segment` 按名称重排关节，支持单独初始化下台。自由段不写入机器人状态。
- `geometry.py` 检查了原短箱、只上、只下和 3 m 方台直出、左右 90° 侧出。镜像交换左右和 roll/yaw 符号，角速度按 `det(M) M ω` 变换，再按真实安装偏置重算身体点。18 类左右接近标签交换后零差异。原片和镜像各 9 段的足底近台区间均一致，36 个碰撞体的逐帧包围盒与新增台体区域零重叠。
- `clock.py` 在距入口 0.10–0.95 m 且向内速度指令 >0.10 m/s 时按距离选帧。满足承重条件后结束上台跟踪，未恢复时等待。自由段可用 `select_exit("left", offset=0.35)` 选择出口并沿边左移锚点。距出口 ≤0.50 m、向外指令 >0.10 m/s、支撑有效时，按骨盆位姿、速度和双踝位置及速度匹配。两个时钟各自记录启动偏移，按秒插值。脚本使用第 255 帧姿态、零速度和设定载荷，四种下台场景分别等待 25 / 150 步后均选中第 254 帧，场景内首位置一致。停住、沿边、后退、单脚支撑和姿态不符均未触发。
- `contacts.py` 通过 `scripts/instinct_rl/play.py` 的可选采集开关获取数据。`scripts/sim2sim/robot.py` 仅抽出共用 URDF 读取函数。原五阶段、Fusion 配置、动作数据和权重均未改动。未启动训练。

```bash
python -m unittest discover -s scripts/tests -p "test_climb58*.py"
python -m unittest discover -s scripts/tests
python scripts/check_repo.py
```

本机全量 **269 项通过**，含 25 项本阶段测试。36 个 Gym 注册、URDF 及数据完整性检查通过。MuJoCo 无窗口核验 3,798 个姿态，踝、膝、腕最大位置误差低于 1.41×10⁻¹⁵ m。真实源姿态与合成载荷的三轮离线分析得到 903 条有效记录。本机没有可运行的 Isaac Lab / Isaac Sim、CUDA 或原教师权重，尚未验证真实承重、Isaac 复位及图形窗口。

**交给 1B.2**　先独立验证只上和只下，把相对环境原点的骨盆位置、世界系速度和目标统一映回原教师坐标系。台上行走与转向由后续策略完成。冻结行走教师 `FUSION_LOCO_CKPT` 预留为 `/root/gpufree-data/climb/instinct_xu/logs/instinct_rl/g1_unified_omni_loco_amp_fusion/20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt`。使用 368 维单帧输入（272 前向高程 + 96）、Actor 均值及 `policy_normalizer_state_dict`，29 维动作，50 Hz，`q_target = q_default + action`。旧 Stage II 的 623 维接口与该权重不兼容。本轮未加载 Fusion。
