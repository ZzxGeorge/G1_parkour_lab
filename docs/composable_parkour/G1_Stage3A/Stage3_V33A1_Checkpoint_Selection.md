# V3.3-A.1 → V3.3-B 初始化模型筛选

## 云服务器命令

在安装了 `scripts/sim2sim/requirements.txt` 依赖的环境执行。脚本只加载 995D Actor 和 RMS，无需 Isaac Sim。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
python scripts/sim2sim/eval_checkpoint_selection.py \
  --train-dir logs/instinct_rl/g1_composable_stage3_v33a1_ppo_995d/20261229_114247_Stage3V33A1_995D_finetune \
  --checkpoints model_500.pt model_1000.pt model_1500.pt model_2000.pt \
  --workers 8 \
  --output-dir logs/checkpoint_selection
```

`--checkpoints` 也接受 `500 1000 1500 2000`。按迭代号从小到大依次评测每个模型，各模型内部使用同一组并行进程数。

- 每次新建 `logs/checkpoint_selection/<时间戳>/`。中断后可在原命令末尾追加 `--resume <时间戳目录完整路径>`，保留相同的训练目录和模型列表。按单次 JSON 恢复进度。
- 已有完整实验七结果时可在首次调用末尾追加 `--reuse-2000 <原评测目录>`。保留原 `config.json`、`plan.json`、`successes/` 和 `failures/`。脚本比较模型 SHA-256、软件版本、物理判据及相关参数，按上下台高度和试次号定位，再逐项比较初始状态。全量网格与精简网格的试验 ID 不同，不能直接按 ID 提取。120 条全部匹配才会复用，否则自动重算。复用成功写入 `model_2000/reuse.json`。

## 测试计划

`generalization_plan.make_plan` 生成唯一的配对计划。仅运行实验七，固定 6 × 3 m 平台和 H0 下台高度。上台高度依次为 0.45、0.50、H0、0.60、0.65、0.70 m，H0 引用原始常量。每个高度 20 个初始状态，四个模型共 480 条。沿用原始初始距离 2.1 ± 0.15 m、横向 ±0.08 m、航向 ±3°、seed 42、摩擦 0.6。静立 0.4 s 后持续发送 (0.8, 0, 0)，不做航向纠偏。物理判据、恢复和失败分类全部使用原 `eval_generalization.py` 链路。

## 阅读结果

- `checkpoint_comparison.md` 给出推荐模型的绝对路径、达标情况、按高度和分组的对照、失败原因及配对变化。每个 `model_N/` 内保留原实验七报告、逐次记录、配置、矩阵和图表，可直接用原评测工具回放。
- `checkpoint_comparison.csv` 每个模型一行。`checkpoint_by_height.csv` 每个模型每档高度一行，包含手撑、右膝承重、手到膝、足部上台等事件。比率使用 0–1，`_k` 和 `_n` 分别保存分子和分母，零分母为 `N/A`。
- `exit_given_up` 和 `success_given_up` 以上台物理恢复为分母，`down_given_trigger` 以下台触发为分母。该字段与原实验七的 `down_given_up_rate` 分母不同。比较出口表现时，报告还将每个模型与最早模型在共同上台恢复的初始状态上配对，减小上台失败导致的样本构成变化。实验七反映持续直行下的综合越障表现，不能单独测量平地航向漂移。
- `success_rate_heatmap.png`、`up_recovery_rate_heatmap.png` 和 `checkpoint_metrics.png` 均附 PDF。

## 推荐规则

1. H0 → H0 完整成功至少 19/20，常规组（0.50、H0、0.60 m）完整成功至少 57/60，上台恢复后到达指定出口至少 95%。三项同时满足才达标。若无模型达标，先最小化三项门槛中的最大缺口，再最小化缺口之和。缺失的条件率按最大缺口处理，报告标明未通过。
2. 在入选模型中优先保留边界组（0.45、0.65 m）上台恢复次数最高者及与其相差 1 次以内的模型。40 次中 1 次对应 2.5 个百分点。
3. 依次比较整体完整成功率、较低的错误边缘率、较低的摔倒率。仍相同时取边界恢复次数更高者，完全相同取较早的模型。0.70 m 只作极限组和总体统计，无独立门槛。

开发时使用合成事件验证配对、统计、复用、筛选和报表。真实推荐以服务器输出为准。
