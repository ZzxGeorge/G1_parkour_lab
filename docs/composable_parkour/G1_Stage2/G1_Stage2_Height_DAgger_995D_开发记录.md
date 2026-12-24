# Stage 2 · 995 维高程图双教师 DAgger

训练任务为 `Instinct-Composable-Height-DAgger-995D-G1-v0`，纯学生任务为 `Instinct-Composable-Height-DAgger-995D-G1-Play-v0`。训练日志保存在 `logs/instinct_rl/g1_composable_height_dagger_995d/<run>/`。

## 实现要点

- `composable_height_cfg.py` 复用 Rev10、Mirror 的真实平台、修正参考与 50 Hz 参考时钟。两位教师共用默认关节姿态、固定原版 PD 和 1.0 动作缩放。保留旧 623 维及 3115 维任务。
- `height_stage2.py` 统一定义观测顺序。学生输入为当前扫描 527、当前指令 3、重力投影 15、机体角速度 15、相对关节位置 145、关节速度 145、实发动作 145，共 995 维。后五项逐项按时间从旧到新堆叠。Isaac Lab 在复位时用初值填满历史，动作清零。换令不清空历史。
- 学生始终读取真实的 torso 31 × 17 网格，间距 0.1 m。Mirror 始终从同一传感器读取中央 31 × 9 的真实扫描。Fusion 默认将支撑面延伸到整个前向 16 × 17 网格，可切回真实扫描。两位教师保留原生 368、448 维观测、冻结的归一化器和确定性 Actor。训练从 Mirror 权重恢复骨盆坐标系与速度约定，无需 AMP 判别器和 AMP 动作库。
- 固定 50% 行走，其余四组各 12.5%。行走按 Fusion 分布换令，最长 10 秒。默认每次行走复位有 20% 概率从 3 × 3 m 平台中央开始，骨盆距边缘 0.55 m 时结束。上下台固定 late 地形及原短箱比例，每组交替使用完整起点和 RSI，每段锁定直行速度 0.4–1.2 m/s。
- `composable_dagger.py` 沿用原有教师适配和采样流程。学生使用独立归一化器、ELU、隐藏层 [256, 128, 128]，输出 29 维。按组计算有效动作 MSE 后加权，空组退出权重归一化，整批无效则跳过更新。接管概率随累计训练轮数从 1 线性降到 0，第 2000 轮后继续查询教师标签。
- `Distill/` 下记录含接管的五组训练指标。技能的 `full` 与 `rsi` 分开统计，结合 `episodes` 读取。纯学生评测关闭接管、RSI、观测归一化更新和跟踪误差终止。按首次发起的全部回合计算物理成功率，先导脚单列。下台沿用 Mirror 的近期稳定双支撑与末帧有效支撑判据。

## Fusion 支撑面与动作差异诊断

`ComposableHeightEnvCfg.fusion_height_scan_mode` 默认为 `support_plane`。平地的支撑面高度为 `env_origin_z`，独立行走平台的顶面为 `env_origin_z + terrain.top - terrain.delta_h`，与复位放置的 3 × 3 m 碰撞箱一致。每步用真实 `torso_link` 传感器高度计算 `z_sensor - z_support - 0.5`，扩展为 272 维，再沿用原生 [−1, 1] 裁剪和归一化。`real` 则读取前向真实射线。两种模式都保留其余 96 维，训练时只推理所选分支。模式写入运行名和 `params/env.yaml`，续训沿用本次传入的配置，复现实验时应显式指定相同模式。

仅诊断脚本同时计算两组动作。它使用 Stage 2 行走回放环境和训练配置中的 Fusion 权重，支持 `--checkpoint` 或 `STAGE2_LOCO_CHECKPOINT` 覆盖，无需学生或 Mirror 权重。

```bash
python scripts/composable_parkour/diagnose_fusion_scan.py --headless --num_envs 160 --steps 250
```

默认 160 个环境按 8 种固定指令、平地和 4 个平台起始距离、4 个边缘方向交叉安排。平台起始距离为 1.35、1.05、0.75、0.575 m，让站立和转向也能覆盖近边缘状态。每步以骨盆到最近边缘的实际距离分组，区间为 [1.2, 1.5]、[0.9, 1.2)、[0.6, 0.9)、[0.55, 0.6) m，平地独立统计。这是分层诊断样本，不能据此推算训练时的平台出现频率。

同一物理状态下，仅替换教师输入的前 272 维。两次推理共用同一冻结的 Actor 和归一化器，只下发 `support_plane` 动作。报告写入 `logs/composable_parkour/fusion_scan/<时间戳>.json`，也可用 `--output` 指定新文件。`bins` 中每个环境每个控制步计一个样本。各组提供总数、指令计数、逐样本动作 RMS、平均绝对差、最大单关节绝对差、逐关节绝对差和变化射线比例的均值、P95、最大值。`overall_rms` 对整组所有样本和关节共同求均方根。射线在裁剪后、归一化前比较，绝对差超过 10⁻⁵ m 计为变化。

## Adaptive RSI 与监督窗口

`composable_height_cfg.py` 中的 `HeightBufferCfg` 集中保存参数。`adaptive_rsi_enabled` 默认开启。开关只控制四组技能内的 RSI 抽样，两种设置共用合法窗口和物理完成判据，均保留 50% 默认起点。行走、教师接管、有效标签门控、观测和五组 MSE 权重不变。

| 累计已完成轮数 | 默认起点 | 均匀 RSI | 自适应 RSI 目标 |
|---|---:|---:|---:|
| 0–1000 | 50% | 50% | 0% |
| 1500 | 50% | 37.5% | 12.5% |
| ≥2000 | 50% | 25% | 25% |
| 关闭 | 50% | 50% | 0% |

1000–2000 轮线性插值，四组独立更新。`HeightBufferCfg` 的 `up_full_start_frame` 和 `down_full_start_frame` 独立于 RSI 范围。Full 复位从每组 `source_frame` 中取第一个不小于目标源帧的缓存索引，跳过上台开头的等待时间。原动作与镜像使用相同设置。

| 技能 | Full 目标源帧（60 Hz） | Full 实际源帧 | Full 索引（50 Hz） | 两种 RSI 源帧闭区间 | RSI 索引闭区间 |
|---|---:|---:|---:|---:|---:|
| 上台原动作、镜像 | 44 | 44.4 | 37 | 44–235 | 37–195 |
| 下台原动作、镜像 | 250 | 250 | 0 | 250–321 | 0–59 |

初始姿态与速度、参考时钟和剩余时长共用 `start_index`，剩余时长为 `(end_index - start_index) / 50` 秒。上台 Full 和 RSI 均可落在索引 37，下台均可落在索引 0。失败归因和分组训练指标使用自动复位前保存的 `start_source`，其中 0、1、2 分别表示 Full、Uniform RSI、Adaptive RSI。

训练时在首次有效登顶承重或越过选定出口并稳定恢复后结束当前片段。若下台 RSI 从动作中途开始、缺失初始化前的台面承重记录，则要求在指定出口外、横向范围内稳定恢复。完整下台仍须依次完成台面承重、跨边、着地和恢复。

纯学生评测和 Play 关闭 RSI。`--up_start_frame 44` 为默认值，按训练 Full 起点上台，参考时长 3.76 秒。`--up_start_frame 0` 包含起步等待，参考时长 4.50 秒。两者都保留原始第 270 帧结束和末帧物理成功判据。下台保持 250–362 帧，行走不变。

采样参考 [BeyondMimic 的时间分桶与非因果核](https://github.com/HybridRobotics/whole_body_tracking/blob/main/source/whole_body_tracking/whole_body_tracking/tasks/tracking/mdp/commands.py)。本任务按实际访问归一化，每 10 个控制步一桶，覆盖完整窗口，上台 23 桶、下台 10 桶。

- 每回合每桶在离开该桶或片段结束时结算一次。默认只使用完整起点、有有效标签、最近 0.2 秒至少一半动作由学生实际执行的访问。短片段按已执行步数计算。历史跨 rollout 保留，复位时清空。
- 跌倒、到达参考末尾仍未完成、跟踪丢失且骨盆倒置并低于地面上方 0.35 m 计为失败。单纯跟踪丢失、非法初始接触、外部复位不计入该次失败率。先导脚不影响完成。
- 逐 rollout 对新增失败数除以新增有效访问数，以 0.05 更新 EMA。没有新访问时保留旧值。每桶累计至少 8 次有效访问才能影响概率。无可用失败信息时按合法帧均匀抽样，实际来源计为均匀 RSI。
- 默认从当前桶向前传播 3 桶，权重依次为 1、0.8、0.64。超出初始化上限的失败将整组权重移回最后可用准备窗口。边缘桶按合法帧数折算，先抽桶，再在桶内均匀抽帧。MSE 仅用于诊断。
- `Distill/<技能>/` 记录三类起点占比、完成率、跟踪丢失率、采样熵、最大概率、最难桶和平均失败率。`hardest_bin` 为零基编号，缺少有效失败分布时为 −1。`bins/<指标>/<编号>` 在首轮及每 50 轮写入各桶 EMA 失败率、概率、访问数、失败数、跟踪丢失数及动作 MSE。`Distill/adaptive_rsi_target` 是课程目标，实际比例看各组 `adaptive_rsi_ratio`。

## 云端使用

以下命令从仓库根目录执行。训练默认使用任务书指定的 Fusion `model_31000.pt` 和 Mirror `model_19000.pt`，各自的运行目录需要保留 `params/agent.yaml`。可通过 `STAGE2_LOCO_CHECKPOINT`、`STAGE2_CLIMB58_CHECKPOINT` 或优先级更高的 `--stage2_loco_checkpoint`、`--stage2_climb58_checkpoint` 覆盖，续训时沿用同一组教师。

```bash
cd /root/gpufree-data/climb/instinct_xu
conda activate isaaclab

# 64 环境、2 轮，独立临时目录，随后仅加载学生进行物理扫描检查和分组评测
bash scripts/composable_parkour/smoke_height_995.sh

# 正式训练。每轮 24 步，每 500 轮保存一次。真实扫描消融将 support_plane 换成 real
bash train.sh --task Instinct-Composable-Height-DAgger-995D-G1-v0 \
  --headless --num_envs 4096 --max_iterations 3000 \
  --adaptive_rsi_enabled true --fusion_height_scan_mode support_plane
```

从零训练或续训均可加 `--adaptive_rsi_enabled true` 或 `--adaptive_rsi_enabled false`。旧权重沿用累计轮数，缺失的统计从零开始。新权重恢复 EMA、分桶计数、动作误差及课程进度，开关取本次配置。两个消融实验应使用同一份起点和相同的评测种子。

```bash
ROOT="$PWD/logs/instinct_rl/g1_composable_height_dagger_995d"
SHARED=$(ls -t "$ROOT"/*/model_1000.pt | head -n 1)
echo "$SHARED"
# 分别启动实验。另一次将 true 换为 false，并沿用同一 SHARED
bash train.sh --task Instinct-Composable-Height-DAgger-995D-G1-v0 \
  --headless --num_envs 4096 --resume --load_run "$(dirname "$SHARED")" \
  --checkpoint model_1000.pt --max_iterations 2000 --adaptive_rsi_enabled true
```

按修改时间选择该实验下最新的学生权重。也可以直接给 `STUDENT` 赋指定文件路径。续训保存到新的运行目录，若需回放续训结果，请重新选择权重。

```bash
ROOT=logs/instinct_rl/g1_composable_height_dagger_995d
STUDENT=$(ls -t "$ROOT"/*/model_*.pt | head -n 1)
echo "$STUDENT"

# 追加 500 轮
bash train.sh --task Instinct-Composable-Height-DAgger-995D-G1-v0 \
  --headless --num_envs 4096 --resume --load_run "$(basename "$(dirname "$STUDENT")")" \
  --checkpoint "$(basename "$STUDENT")" --max_iterations 500 \
  --adaptive_rsi_enabled true --fusion_height_scan_mode support_plane

EVAL=scripts/composable_parkour/evaluate_height_995.py
# 同一权重、同一种子，两次综合评测均覆盖 4 个技能和 8 个行走方向，各 128 回合
python "$EVAL" --checkpoint "$STUDENT" --headless --seed 2027 --episodes 128 --up_start_frame 44
python "$EVAL" --checkpoint "$STUDENT" --headless --seed 2027 --episodes 128 --up_start_frame 0

# 图形会话中任选一条回放。上台可将 44 换成 0
python "$EVAL" --checkpoint "$STUDENT" --play up_original --up_start_frame 44
python "$EVAL" --checkpoint "$STUDENT" --play up_mirror --up_start_frame 44
python "$EVAL" --checkpoint "$STUDENT" --play down_original
python "$EVAL" --checkpoint "$STUDENT" --play down_mirror
python "$EVAL" --checkpoint "$STUDENT" --play loco --direction side_right --loco-surface flat
```

评测 JSON 默认写入 `logs/composable_parkour/height_995_eval/`。顶层 `up_start_frame` 保存请求值，各技能汇总和逐回合记录中的 `start_source_frame`、`start_index` 保存实际源帧与缓存索引。可用 `--group skills`、`--group loco` 或单技能名（如 `--group up_mirror`）限定评测范围。行走支持 `stand`、`forward`、`backward`、`side_left`、`side_right`、`pivot_left`、`pivot_right`、`mixed`，回放另支持 `random`。

## 验证范围

Full 起点变更后通过 14 项 CPU 测试。用真实 Climb58 缓存核对了两种上台起点的姿态、参考时间、剩余时长和原始结束帧，并检查四组训练采样、同索引不同来源的失败归因、单技能与综合评测记录、学生续训加载。未启动 GPU 仿真或正式训练。

Fusion 支撑面变更后通过 14 项 Stage 2 CPU 测试。使用真实 Climb58 缓存及模拟传感器核对复位箱体高度、原点偏移、躯干高度变化和真实扫描隔离，使用临时教师权重验证成对推理、动作下发、距离分桶与统计。正式 Fusion 权重的差异数值需在云端运行诊断获得。

Adaptive RSI 变更后共通过 19 项 CPU 测试，覆盖真实缓存映射、失败前的准备窗口、归因、EMA、采样课程、物理完成、日志与原有 Stage 2 和 Mirror 回归。另用合成环境和临时权重将计数设在 999 轮，跑一次真实 Runner 更新生成同一份 `model_1000.pt`，开关两种配置各续训一轮至 1001，验证了旧权重兼容性与纯学生加载。没有启动正式训练。

本地通过 8 项新增 CPU 测试和 4 项 Mirror 动作回归测试。仓库检查通过 40 个 Gym 入口、机器人资源和 NPZ 完整性检查。使用仓库真实 Climb58 数据测试复位与参考，另用合成环境、临时教师权重和实际 OnPolicyRunner 完成 8 × 24 步单轮训练、保存、续训加载及纯学生输出对比。该测试模拟了 GPU 显存日志接口。

本机无可用 CUDA、Isaac Sim 运行环境及两份正式权重。云端短测将检查五组有效样本、原生教师动作均值、实际下发动作历史、更新和纯学生加载，并对照真实碰撞体检查扫描。实际成功率和显存需求待云端测量。
