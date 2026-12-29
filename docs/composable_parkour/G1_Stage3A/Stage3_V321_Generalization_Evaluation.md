# Stage 3 V3.2.1 · MuJoCo 995D 自动化泛化评测

本工具只评测 Actor。它复用现有 50 Hz 播放器、29 关节 PD 控制、action scale、527 点真实高程图、五帧历史和冻结观测归一化器。每一步都调用同一个确定性 Actor。接触事件与平台位置用于统计和生成外部速度指令，不进入 995 维观测。当前支持带相同观测顺序、Actor 和 RMS 权重格式的其他阶段模型，加载时核对实际接口，不依赖 V3.2.1 名称。

## 1. 直接使用

在仓库根目录执行。脚本支持 Windows 和 Linux，下面使用 Bash。已装齐依赖时可跳过安装。指定模型文件或运行目录都可以，目录按 `model_N.pt` 的最大轮数选取。每次新评测在输出父目录内创建独立时间戳子目录，启动时打印 `Run directory`。

```bash
git pull --ff-only origin main
python -m pip install -r scripts/sim2sim/requirements.txt
read -r -p 'V3.2.1 checkpoint 或运行目录 > ' MODEL
EVAL=scripts/sim2sim/eval_generalization.py
OUT=logs/generalization_eval/v321
```

### 自定义平台与键盘控制

```bash
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" \
  --spawn ground --platform-length 10 --platform-width 10 --platform-height 0.60 \
  --speed 0.8 --yaw-rate 1.57
```

默认长宽高为 3 m、3 m、0.585843026638031 m。`--spawn platform` 从台面中央开始。W/S 前后，A/D 侧移，Q/E 转向，空格停止，L 调速面板，P 暂停，R 复位，G/T 切换到地面或台面。界面显示当前长宽高。默认交互播放和可视化复现需要图形桌面。

### 快速跑完七组

```bash
python "$EVAL" --checkpoint "$MODEL" --scale quick --experiments all \
  --workers 2 --seed 42 --output-dir "$OUT/quick"
```

quick 取 29 个条件，每个条件默认 1 次。长度、宽度各取 1 和 3 m，高度取 0.45、H0、0.70 m，角度取 −30°、0°、30°。运动和四向下台采用 3 m 方台，组合高度采用 0.45 m 与 H0 的 2×2 配对。只用于检查流程。

### 正式评测与独立实验

```bash
python "$EVAL" --checkpoint "$MODEL" --scale full --experiments all \
  --trials 20 --seed 42 --workers 4 --speed 0.8 --friction 0.6 --output-dir "$OUT/full"
```

只跑第七组时使用下面的命令。正式全量已包含这一组，通常不必重复运行。

```bash
python "$EVAL" --checkpoint "$MODEL" --experiments 7 \
  --trials 20 --seed 42 --workers 4 --output-dir "$OUT/heights"
```

默认 headless，`--workers` 默认为 1。每个 CPU 进程使用一个 PyTorch 推理线程和独立的 MuJoCo 状态，重复使用同尺寸场景。可根据主机 CPU 和内存调整。`--experiments 3,7` 和 `--experiments 3 7` 均可。实验参数集中在 `generalization_plan.Protocol`。支持 `--lengths`、`--widths`、`--heights`、`--angles`、`--sizes`、`--exit-edges=+X,+Y,-Y,-X`、`--bridge-length`、`--bridge-width`、`--up-heights`、`--down-heights`。例如自定义两个高度轴：

```bash
python "$EVAL" --checkpoint "$MODEL" --experiments 7 --trials 3 \
  --up-heights 0.45 0.55 0.65 --down-heights 0.50 0.60 \
  --bridge-length 6 --bridge-width 3 --output-dir "$OUT/custom"
```

`--config protocol.json` 可指定其他字段，如 `{"distance_jitter":0.1,"yaw_jitter_deg":2.0}`。优先级为命令行、JSON、预设。改变模型时优先直接使用保存的初态清单。

### 续评、对照与失败复现

`RUN` 应指向具体的时间戳子目录，含 `config.json` 与 `plan.json`。Ctrl+C 后可以继续。每个已完成的试次以原子替换方式落盘。续评使用原模型哈希和原始计划，仅执行缺失的试次。模型移动后可用 `--checkpoint` 指定同一文件的新位置。

```bash
read -r -p '原评测的时间戳目录 > ' RUN
python "$EVAL" --resume "$RUN" --workers 4
```

使用另一份权重严格复用原始条件、种子及每个初态，创建新的对照目录。`comparison.csv` 按两个运行都已完成的 trial ID 配对，给出基准和新模型的成功率、各自的 Wilson 区间、差值（百分点）、由失败变成功和由成功变失败的次数。

```bash
read -r -p '另一份 995D checkpoint > ' OTHER
python "$EVAL" --checkpoint "$OTHER" --cases-from "$RUN" \
  --workers 4 --output-dir logs/generalization_eval/comparison
```

按 ID 可重跑任意已计划试次，也可以直接指定失败文件。下列两种方式任选其一。去掉 `--visualize` 可在无桌面的服务器复现并查看 JSON。复现不改写评测结果。

```bash
read -r -p 'trials.csv 中的 trial_id > ' ID
python "$EVAL" --replay "$RUN" --trial-id "$ID" --visualize
python "$EVAL" --replay "$RUN/failures/$ID.json" --visualize
```

## 2. 实验设计

`H0 = 0.585843026638031 m`。全量共 160 个条件，默认每个 20 次，即 3,200 个独立回合。速度 0.8 m/s、摩擦 0.6、种子 42，开始先静立 0.4 s。单次运行中，相同重复编号使用共同随机数，降低不同条件的初态差异。每个条件内部采用不同的距离、切向偏移和朝向。

| 组 | 条件 | 条件数 | 主要判据 |
|---|---|---:|---|
| 1 长度 | 1、1.5、2、2.5、3、4、6、8、10 m | 18 | 独立上台和下台 |
| 2 宽度 | 1、1.2、1.5、2、2.5、3、4、6、8、10 m | 20 | 独立上台和下台 |
| 3 高度 | 0.35、0.40、0.45、0.48、0.50、0.52、0.54、0.56、H0、0.60、0.62、0.64、0.66、0.68、0.70、0.75 m | 32 | 启动、手撑、膝撑、足部、恢复、完整成功分开统计 |
| 4 角度 | 0° 和 ±5、±10、±15、±20、±30、±45° | 26 | 固定指定角度并反推初态，无额外航向噪声或途中校正 |
| 5 台上运动 | 3、6、10 m 方台 | 3 | 上台恢复后完成 11 段运动与停稳 |
| 6 指定出口 | 三种方台 × +X、+Y、−Y、−X | 12 | 经中心转向，指定出口下台后恢复行走 |
| 7 高度组合 | 两轴均为 0.45、0.50、0.55、H0、0.60、0.65、0.70 m | 49 | 上台、跨平台、下台、继续行走 |

- 第 1–4 组均从目标边缘反推初始位置。沿行进方向的名义距离上台 2.1 m、下台 1.2 m，距离扰动 ±0.15 m，横向 ±0.08 m，航向 ±3°（第 4 组除外）。下台按箱体可用范围缩短助跑，预留 0.27 m。长箱不会额外增加独立下台的助跑时间。
- 第 5 组按尺寸和恢复位置规划停稳、前进、停止、左右横移、后退、左右转向、双向前进转弯、最终停止。统计每段有符号位移和转角，保存净位移、总路程、净航向、累计转角及实测速度误差。未能完成整段序列的试次不会记成功。
- 第 6 组从 −X 侧上台，经中心附近（半径 0.30 m）瞄准目标边缘中点外侧。仅高层速度指令随实际位姿更新。大角差先原地转向，开始下台后保持前进。−X 任务也必须先完成台上运动，避免刚上台就跌回入口被记成功。
- 第 7 组默认中间平台 6 m × 3 m，在 +X 方向持续发送前进指令。`z_top=max(H_up,H_down)`，`z_entry=z_top−H_up`，`z_exit=z_top−H_down`。两块静态地面在平台下方衔接，平台外各延伸 12 m，替代无限平面。三块真实碰撞几何同时用于接触和扫描。
- 第 6、7 组上台后只切换指令逻辑与目标支撑面的计数器。每个试次仅在开始时复位，机器人、历史动作和 5 帧观测全程连续。

## 3. 物理判据与统计口径

- 用目标边缘外法向为 x、切向为 y、竖直向上为 z 统一四方向出口。上台进入 0.40 m 触发带，出口到达为内侧 0.40 m，开始下台为内侧 0.20 m，均检查在边缘宽度内且指令有正向法向分量。
- 台面手腕和右膝接触以 10 N 为阈值，单足 30 N。手撑、右膝和手到膝为诊断项，低台可直接迈上。仅骨盆或躯干实际地形接触力达 30 N 时计摔倒，不用大倾角直接判摔倒。
- 恢复要求目的面真实足部承重，合力 ≥160 N、骨盆相对支撑面高度 ≥0.68 m、骨盆竖轴在世界 z 方向的投影 >0.8、手膝卸载至 ≤15 N、竖直速度绝对值 ≤0.35 m/s。连续 3 拍双支撑或持续 0.16 s 稳定行走且两脚均曾承重。下台要求受控越边、真实下层承重，保留 1.65 m/s 法向越边速度上限和 0.34 s 最大腾空时间。先落足后骨盆越边也能记录。
- 上台独立测试物理恢复后立即发停止指令。独立下台和连续任务下台恢复后继续前行。额外观察 1.2 s。每个运动段用后半段（最长 0.5 s）检查支撑和指令响应，至少一半有效承重。非零运动需要实测投影位移或有符号转角达到指令积分的 25%，末段均速误差不高于目标幅度的 65% 与绝对容差两者较大值。线速度绝对容差 0.20 m/s，角速度 0.35 rad/s。目标为零时检查平均速率，防止反复晃动相消。
- 物理恢复与完整成功分开统计。连续任务要求上台、台面运动、到达目标出口、受控下台恢复、恢复后跟随全部完成。各阶段同时给出全试次比例和相对于前一阶段的条件比例。第七组第二张矩阵分母为已上台恢复的试次，途中失败留在分母。恢复后失败的分母是已完成目标物理恢复的试次，链式任务要求上下台均恢复。手到膝分母为有手撑的试次，右膝需在手撑同时或之后承重。
- 台上运动稳定率以上台恢复为分母，要求没有跌落、错边或摔倒，并通过所有段落的支撑检查。完整成功还要求各段实际响应。速度误差对有运动记录的回合等权平均，包含失败回合在中止前的已执行部分。失败原因计数和各事件的独立标志同时保留。
- 超时预算按实际初始距离除以前进速度，再加上台 7 s 或下台 5 s。连续任务上台后按平台最大边长与速度追加行走和转向时间。跟随或运动序列从恢复后下一拍独立计时。

## 4. 输出与实现

| 目录或文件 | 内容 |
|---|---|
| `config.json`、`plan.json` | 完整参数、模型路径和 SHA-256、运行库版本、实际初态清单 |
| `trials.csv` | 每次初始位置/航向、三段地形高度、事件时间、退出原因、运动误差和分段响应 |
| `summary.csv`、`summary.md` | 分条件统计和可阅读报告，每个比例附 `_k`、`_n`、`_low95`、`_high95`。区间为双侧 95% Wilson |
| `comparison.csv` | 用 `--cases-from` 配对、且源目录有结果表时生成 |
| `failures/`、`successes/` | 每个已完成试次的原子 JSON，作为续评依据 |
| `exp7_*.csv` | 上台恢复率、给定上台恢复的下台恢复率、完整成功率三张矩阵 |
| `figures/` | 前四组 UP/DOWN 曲线、台上稳定与误差图、出口柱图及三张热力图，共 9 组 PNG 和矢量 PDF。热力图横轴 H_down、纵轴 H_up，缺分母显示 N/A |

`eval_generalization.py` 负责多进程调度、存档和可视化。`generalization_plan.py` 集中管理条件和随机化，`generalization_episode.py`、`generalization_motion.py` 调度速度命令，`generalization_contacts.py` 复用 `height_eval.py` 的接触与恢复逻辑。`generalization_results.py` 和 `generalization_figures.py` 汇总、计算区间并绘图。原有 `play_height_995.py`、`height_robot.py` 和 `policy.py` 扩展平台尺寸、真实地形和模型兼容。未修改训练算法、奖励、网络或权重。

## 5. 本机验证与限制

- 15 项新增 CPU 测试通过，另有 15 项已有播放器与策略回归测试通过。覆盖真实 MuJoCo 不对称地形的碰撞与 527 点逐射线检查、四方向出口、低台无手膝、落地顺序、错误边缘与过快越边、连续历史、静止拒绝、条件率和 Wilson 区间。`scripts/check_repo.py` 检查 462 个 Python 文件、46 个注册任务及资源通过。
- 以合成零权重在真实 MuJoCo 上执行双进程 quick，29 个试次全部完成，输出九组 PNG/PDF 和三张矩阵。零权重不能行走，结果只验证执行、失败与空分母分支。成功路径使用可控状态与承重轨迹测试。用合成存档验证中断续评、按失败文件重跑、异模型复用相同样本及配对结果。
- 按需求自行确定了短平台助跑余量、运动段顺序、航点和末段响应阈值。MuJoCo 使用地形接触法向与实际支撑力，和 Isaac Lab 传感器存在差异。实验 6 有高层导航，实验 7 持续直行，二者不宜混合解释为同一能力。
- 未启动真实权重的正式评测。GUI 窗口交互尚未实机验证。跨平台浮点或物理引擎版本差异可能影响轨迹，建议两份模型使用相同软件版本和 `--cases-from`。
