# Stage 1B.3 Step35 镜像变速教师

## 实现范围

新增 `Instinct-Composable-Step35-Mirror-G1-v0` 与 `Instinct-Composable-Step35-Mirror-G1-Play-v0`。单策略从零训练，四组固定各占 25% 环境。沿用 1B.2 的 448D Actor（67 参考、279 真实高程、6 骨盆、96 本体与上一动作）、610D Critic、512/256/128 ELU、原 PD、29 维动作、缩放 1.0 和 50 Hz PPO。默认 `edge`，可用 `--coordinate_frame global|object|edge`。未加入 AMP、BC、Push 或新进度奖励。

- `scripts/composable_parkour/{prepare,replay,evaluate}_step35.py` 分别负责提取与审计、离线参考回放、教师回放与选模。复用 `scripts/tools/convert_parkour_motions.py` 和 PHP BIN/NPZ 浏览工具。
- `source/instinct_rl/instinct_rl/composable_parkour/step35_*.py` 实现离线 IK、缓存与时钟、地形、RSI 和动态完成判据。共享 `mirror_terrain.py` 增加平台中心和课程扩展点，修正 float32 恰好 65% 时的边界比较。
- `source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/` 新增 Step35 buffer、环境、runner 配置及任务注册。1B.2 提取了平台构造方法。新 PPO 适配器在 `algorithms/step35_teacher.py`，沿用原有损失、采样和优化器，`scripts/instinct_rl/cli_args.py` 在建场景前恢复配置。
- `step35_version=1` 独立于 Climb58。checkpoint 保存权重、优化器、双归一化器、迭代、坐标、窗口、倍率、槽位、课程窗口和四组 RSI 状态。续训重新复位物理场景。`Step35Cache.sample_phase` 可直接指定方向、镜像、归一化源相位、高差和倍率。本轮未开发后续学生、统一策略或 Climb76 教师。
- 按本轮明确要求推送 GitHub，覆盖任务书中的“无需提交或推送”说明。

## 数据和运动学结果

取 `database_g1_step.bin` 第一段原动作 [0,2100)，配 `terrain/step/box_mirror.json`，60 Hz。原箱沿局部 Y 前进，长、宽、顶高分别为 0.747059、0.394118、0.352347 m。镜像仅在边缘局部系生成一次，交换关节和接触，重新 FK。训练数据随仓库提供，位于 `data/composable_parkour/step35/`，包含 `step35_up_retargeted.npz`、`step35_down_retargeted.npz`、`step35_ik.npz`。无需同步整个 PHP 库。

| 方向 | 存储范围（左闭右开） | Full 至末帧（含） | 尾段 | 倍率 | 原速 / 最慢控制步 |
|---|---|---|---|---|---|
| UP | [670,777) | 670–776 | 765–776 | 0.85–1 | 89 / 104 |
| DOWN | [740,841) | 765–830 | 810–830 | 0.90–1 | 55 / 61 |

先在 H0 联合优化骨盆 Z 和双腿 12 关节，用 Rev10 八个足底球约束穿透、滚动支撑和相邻帧滑移。再按脚和骨盆的支撑转换生成 −4、−2、0、+2、+4 cm 五档缓存。跨重叠窗口统一求导，启动时重建身体目标。在线先插值高度，再按 `min(f0 + 60 α t, end)` 插值，旋转走最短弧，各速度仅乘一次 α。UP 固定入口向前延长，DOWN 固定出口向后延长，重定位不再加高。首个越过末帧的控制步结算精确终点，失败优先。

| 原箱指标（左 / 右） | 原始 | 标称修正 |
|---|---|---|
| 最大穿透 mm | 27.57 @734 / 28.06 @769 | 0 / 0 |
| 标记支撑期最大离面 mm | 39.16 / 13.93 | 4.66 / 2.89 |
| 同一最低球平均水平滑移 mm/帧 | 2.082 / 1.854 | 1.326 / 1.171 |
| 第 765 帧右脚趾球心到出口余量 mm | 16.32 | 14.93 |
| 最大关节帧差 / 二阶差分 rad | 0.21495 / 0.08540 | 0.21418 / 0.08496 |

五节点在原箱和上下台延长场景的离线检查均无穿透、无关节越限。节点与中点共九档，按 1/8 帧间隔抽查，最小间隙约 0.105 mm。支撑标记只用于准备、初始化和离线核验，真实得分使用仿真载荷。

## 训练与选模

- 每组独立交替 Full 和 RSI，按显式 `is_full` 分类。RSI 从有支撑的片段取样，UP 最晚 751，DOWN 最晚 798，至少留 16 步。每组 10 个相位箱，16 次访问后启用失败率 EMA（0.05），向前传播权重 1、0.8、0.64，至少一半均匀。定位扰动按边缘两轴各至多 1 cm，支撑球留 6 mm 余量。
- 六项跟踪各权重 1，尾段用 smoothstep 从 1 降到 0.3。动作变化、关节限位、异常接触权重保持 −0.1、−10、−0.5。脚在目标面竖直力达到 30 N 连续 2 步确认。UP 需两脚接续、越入口、末 0.12 s 仍有台面支撑且未落到远端低地。DOWN 需台面支撑起步、越指定出口、两脚接续落低地。骨盆相对目标支撑面高 0.6–1 m，允许单脚支撑和短暂腾空。手腕或膝部持续超过 30 N 达 2 步按失败终止。首脚同刻或未确认记 unknown，不能计入选侧正确。
- 三档分别开放 5、8、12 个真实槽位，最小长宽从 1.5×1.5 到 1×1、0.75×0.8 m，最高 3×3 m。顶高变化为 0、±2、±4 cm，实体厚 0.40 m。每组同级至少 512 个 Full 结束后，四组最低物理完成率达到 65%、75% 依次晋级。只影响后续复位。
- W&B 看 `Train/Step35/stage`、各组 `last_window_completion` 和 `last_window_completed_correct`。细分见 `Step35/<组>/full`、`Step35/<组>/rsi`、`Step35Full` 和 `Train/Step35RSI`。重点关注第二脚接续率、未知侧、失跟及低速短台表现。评测仅取每个环境第一次 Full 回合，冻结归一化和课程，不探索。选模比较各组和倍率中的最低完成且选侧正确率。
- 首训可追加 Hydra 覆盖 `env.scene.motion_reference.motion_buffers.mirror.variable_speed=false` 固定原速，或 `env.scene.motion_reference.motion_buffers.mirror.fixed_alpha=0.95` 固定倍率，或 `env.scene.motion_reference.motion_buffers.mirror.sampling.adaptive=false` 均匀 RSI。

## 本地准备与检查

Windows 仓库根目录，使用本机 pattern 环境和已有 MuJoCo 依赖。已有三个 NPZ 时，第一条准备命令可改为 `python scripts/composable_parkour/prepare_step35.py --audit-only`。审计文件为 `output/step35_audit/step35_audit.json` 和 `step35_events.csv`。

```powershell
conda activate pattern
$env:PYTHONPATH = "$PWD\tmp\mj_local;$PWD\source\instinct_rl;$env:PYTHONPATH"
python scripts/composable_parkour/prepare_step35.py --php-dir .\php_parkour --headless
python scripts/composable_parkour/replay_step35.py --group up_original --raw --terrain original --alpha 1
python scripts/composable_parkour/replay_step35.py --group up_mirror --terrain short --alpha 0.85 --height-delta 0.04 --keypoints
python scripts/composable_parkour/replay_step35.py --group down_original --terrain square --alpha 1
python scripts/composable_parkour/replay_step35.py --group down_mirror --terrain short --alpha 0.90 --height-delta -0.04
python -m unittest discover -s scripts/tests -p "test_step35*.py"
```

参考播放器按 50 Hz 决策时刻显示 BIN 浮点帧号，空格暂停，左右单步，上下调显示速度，R 重播，F 跟随，K 关键点。完整 60 Hz 存储段可用 `python scripts/composable_parkour/replay_parkour.py --npz data/composable_parkour/step35/step35_down_retargeted.npz` 查看。

本地通过 16 项 Step35、29 项 1B.2 镜像回归和 7 项通用播放器测试。真实 BIN、Rev10 FK、四组无窗口 MuJoCo 回放、变速终点、复位、末段权重、一次 CPU PPO 更新和 checkpoint 往返已验证。动态判据测试使用真实参考与模拟载荷，射线检查使用合成命中点。未运行 Isaac Lab、正式训练或实机，云端需核对 PhysX 接触、真实射线和 W&B 输出。离线结果不代表策略成功率。

## Linux 云端

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
conda activate isaaclab
TASK=Instinct-Composable-Step35-Mirror-G1-v0
LOG=logs/instinct_rl/g1_composable_step35_mirror

# 独立短跑
bash train.sh --task "$TASK" --headless --num_envs 64 --max_iterations 2 \
  --logroot logs/composable_parkour/step35_smoke

# 从零训练，每 500 轮保存。显存紧张时可用 2048 个环境
bash train.sh --task "$TASK" --headless --num_envs 4096 --max_iterations 3000 \
  --logger wandb --log_project_name G1_Stage1B3 --coordinate_frame edge --seed 42

# 选最近一次包含 model_3000.pt 的首训，也可手动指定完整路径
CKPT=$(ls -1d "$LOG"/*/model_3000.pt | sort | tail -n 1)
echo "$CKPT"

# 续训新建运行目录，从第 3000 轮追加 1000 轮
bash train.sh --task "$TASK" --headless --num_envs 4096 --max_iterations 1000 \
  --resume --load_run "$(basename "$(dirname "$CKPT")")" --checkpoint "$(basename "$CKPT")" \
  --logger wandb --log_project_name G1_Stage1B3
```

使用可显示 GUI 的终端逐组回放，关闭当前窗口进入下一组。批量评测默认开启有界复位扰动，`--no-perturb` 可关闭。用 `--platform-height 0.38` 指定绝对台高，兼容旧别名 `--height`。两者都写入 `platform_height`，避免与 Isaac Sim 窗口高度冲突。JSON 位于 `logs/composable_parkour/step35_eval/`。

```bash
EVAL=scripts/composable_parkour/evaluate_step35.py
for GROUP in up_original up_mirror down_original down_mirror; do
  python "$EVAL" --checkpoint "$CKPT" --play "$GROUP" --terrain square --alpha 1.0
done

# 标称筛查，每组每倍率 32 局。--checkpoint 后可并列多个同版文件
python "$EVAL" --checkpoint "$CKPT" --headless --terrain square --alpha sweep \
  --episodes 32 --seed 42 --check-scan

# 末级复评，每组每倍率 100 局，共 1200 局
python "$EVAL" --checkpoint "$CKPT" --headless --terrain late --alpha sweep \
  --episodes 100 --seed 42 --check-scan
```
