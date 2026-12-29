# Stage 3 V3.3-C.1 · Climb58 评测记录

冻结 V3.3-B 的 `20261229_155623_Stage3V33B_995D_finetune/model_2500.pt`。默认路径已写入评测入口，缺失时停止，允许用 `--checkpoint FILE.pt` 明确指定其他模型。沿用 Rev10、50 Hz、五帧 995D、真实地形和 Actor/RMS。无需 Isaac Sim、教师或 IK 缓存。没有改动训练代码。

## 运行

在服务器仓库根目录、已有的 MuJoCo Python 环境执行。默认每格前两个起点先完成时序和前缀检查，合格结果计入 20 次。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
python scripts/sim2sim/eval_v33c.py --suite all --trials 20 --seed 42 --workers 8 \
  --output-dir logs/generalization_eval/v33c \
  --reuse-dir logs/generalization_eval/v33b/b_selection logs/generalization_eval/v33c
```

- 单独冒烟可用 `--trials 2 --workers 2`。单项使用 `--suite c1`、`c2`、`c3`、`e6`、`e7`、`heading`，支持一次列出多项。`regression` 合并后三项。C1 可单独加 `--c1-height 0.50` 或 `0.65`。只对薄弱分组换 `--seed 43` 复核。
- `--reuse-dir` 接受原 E6/E7 或 C.1 结果目录及其上层目录。核对完整模型 SHA-256、仿真版本、接触门槛、协议和实际起点，按条补缺。可用同一条命令接续中断的任务，汇总写入新目录。独立旧版航向报告缺少模型摘要，只复用带摘要的 C.1 航向评测。另加 `--a1-dir` 指向单个 A.1 原始 E7 结果目录可比较同初态样本。
- 初筛参数可覆盖。默认 `--e7-threshold 0.95 --c1-threshold 0.80 --early-stop-threshold 0.90 --paired-drop-threshold 0.10 --min-pairs-threshold 10`。初筛用于选择复核项，不会发起训练。

## 试验与计分

| 分组 | 默认记录数 | 关键判据 |
|---|---:|---|
| C1 | 80 | 20 个登顶前缀，每个前缀 4 支。首次恢复后下一拍执行前进、停车或原地左右转，时长分别为 60、60、79、79 拍 |
| C2 | 200 | 上下台各 20 个起点，共用持续前进对照。提前撤令独立停车 75 拍，动作中改令一直保持到恢复后 60 拍 |
| C3 | 780 | 固定角度联合高度 440 条，长宽 280 条，短台连续 60 条。长宽共用 3×3 m 对照。同高 0° 无额外偏航扰动 |
| E6 / E7 | 80 / 120 | 6 m 方台四出口航点导航与 6×3 m 无纠偏连续通过分开统计，原逻辑不变 |
| 平地航向 | 12 | 4 个速度，分别直行、左转后直行、右转后直行，直行段 25 s |

- C1 确定性重放，比较事件拍、MuJoCo 积分与控制状态、上一动作、五帧历史及接触事件和计数器。另跑连续前进校验末态，不计第五支。若前缀或时序不一致，保存 `prefix_checks.json` 并停止配对汇总。N 是起点数，R 是登顶状态数，K 是四支全通过数。响应复用 Movement 的末段速度、有效运动及支撑判据。90° 误差另计。未登顶时条件率留空。
- C2 使用实际撑手或有效外摆。第 t 拍测到事件，第 t+1 拍读入改令。撤令前后独立监测手膝足接触、外摆和越边，停稳要求仍在原支撑面。落地或恢复同拍触发计过晚。只在有效干预起点上计算相对基线的恢复变化。某方向左转或右转发生配对恢复净损失时，该组自动追加 20 条圆弧接近，法向余量首次降至 0.40 m 后切换复合指令，已发生接触或外摆则记录过晚。追加组不混入主干预统计。
- C3 独立长、宽、角度用原 E1/E2/E4 循环，按入场带读取实际偏航、速度、侧偏和支撑脚。短台另用两套承重计数器，共享每拍物理接触。要求至少一足台面承重、向前通过、受控离台、下层恢复和 1.2 s 跟令。标准 UP 恢复单列，允许登顶未站稳就下台。
- 仅 E6 使用原有航点纠偏。E7 的 0.45 和 0.70 m 上台单列为训练范围外压力项。C1 阈值按 K/R 计算，E7 常规组按 57/60 计算。

## 输出和回放

进入终端打印的首个 `Run directory`。先看 `summary.md` 和 `summary.csv`，再看 `trials.csv`、`failures.csv`、`figures/` 下的 PNG/PDF 和 `heading/` 的原始航向曲线。配置、支撑面、初始位姿和指令计划保存在 `config.json` 与 `plan.json`，分支通过 `prefix_id` 关联。每条试次单独保存到 `successes/` 或 `failures/`。

```bash
read -r -p 'C.1 结果目录 > ' RUN
read -r -p 'trial_id > ' ID
python scripts/sim2sim/eval_v33c.py --replay "$RUN" --trial-id "$ID" --visualize
```

无图形桌面时去掉 `--visualize`。也可以直接 `--replay "$RUN/failures/$ID.json"`。回放核对模型摘要，迁机可指定同一权重的新路径。

## 本地验证

MuJoCo 3.3.7 和 CPU PyTorch。17 项新测试和 22 项回归通过。真实 Rev10 模型配合脚本化运动和载荷，验证同状态分支、下一拍改令、过晚干预、撤令后惯性越边、短台未标准登顶即下台及异常穿越。两起点零动作测试权重完成 126 条地形记录与 12 个航向工况，验证多进程、无有效登顶时的空分母、结果复用、图表和失败回放。

本机没有选定的 B 权重。正式 B 试次数为 0，实际通过率、掉点分布及训练建议以服务器输出为准。
