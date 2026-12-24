# Stage 2 · 995 维高程图双教师 DAgger

训练任务为 `Instinct-Composable-Height-DAgger-995D-G1-v0`，纯学生任务为 `Instinct-Composable-Height-DAgger-995D-G1-Play-v0`。训练日志保存在 `logs/instinct_rl/g1_composable_height_dagger_995d/<run>/`。

## 实现要点

- `composable_height_cfg.py` 复用 Rev10、Mirror 的真实平台、修正参考与 50 Hz 参考时钟。两位教师共用默认关节姿态、固定原版 PD 和 1.0 动作缩放。保留旧 623 维及 3115 维任务。
- `height_stage2.py` 统一定义观测顺序。学生输入为当前扫描 527、当前指令 3、重力投影 15、机体角速度 15、相对关节位置 145、关节速度 145、实发动作 145，共 995 维。后五项逐项按时间从旧到新堆叠。Isaac Lab 在复位时用初值填满历史，动作清零。换令不清空历史。
- 三个网格使用相同的 torso 朝向和 0.1 m 分辨率。每步共用一次 31 × 17 射线检测，再从未裁剪的原始传感器读数分别取 Fusion 的前向 16 × 17、Mirror 的中央 31 × 9。教师各自使用原生 368、448 维观测、冻结的归一化器和确定性 Actor。训练从 Mirror 权重恢复骨盆坐标系与速度约定，无需 AMP 判别器和 AMP 动作库。
- 固定 50% 行走，其余四组各 12.5%。行走按 Fusion 分布换令，最长 10 秒。默认每次行走复位有 20% 概率从 3 × 3 m 平台中央开始，骨盆距边缘 0.55 m 时结束。上下台固定 late 地形及原短箱比例，每组交替使用完整起点和 RSI，每段锁定直行速度 0.4–1.2 m/s。
- `composable_dagger.py` 沿用原有教师适配和采样流程。学生使用独立归一化器、ELU、隐藏层 [256, 128, 128]，输出 29 维。按组计算有效动作 MSE 后加权，空组退出权重归一化，整批无效则跳过更新。接管概率随累计训练轮数从 1 线性降到 0，第 2000 轮后继续查询教师标签。
- `Distill/` 下记录含接管的五组训练指标。技能的 `full` 与 `rsi` 分开统计，结合 `episodes` 读取。纯学生评测关闭接管、RSI、观测归一化更新和跟踪误差终止。按首次发起的全部回合计算物理成功率，先导脚单列。下台沿用 Mirror 的近期稳定双支撑与末帧有效支撑判据。

## 云端使用

以下命令从仓库根目录执行。训练默认使用任务书指定的 Fusion `model_31000.pt` 和 Mirror `model_19000.pt`，各自的运行目录需要保留 `params/agent.yaml`。可通过 `STAGE2_LOCO_CHECKPOINT`、`STAGE2_CLIMB58_CHECKPOINT` 或优先级更高的 `--stage2_loco_checkpoint`、`--stage2_climb58_checkpoint` 覆盖，续训时沿用同一组教师。

```bash
cd /root/gpufree-data/climb/instinct_xu
conda activate isaaclab

# 64 环境、2 轮，独立临时目录，随后仅加载学生进行物理扫描检查和分组评测
bash scripts/composable_parkour/smoke_height_995.sh

# 正式训练。每轮 24 步，每 500 轮保存一次
bash train.sh --task Instinct-Composable-Height-DAgger-995D-G1-v0 \
  --headless --num_envs 4096 --max_iterations 3000
```

按修改时间选择该实验下最新的学生权重。也可以直接给 `STUDENT` 赋指定文件路径。续训保存到新的运行目录，若需回放续训结果，请重新选择权重。

```bash
ROOT=logs/instinct_rl/g1_composable_height_dagger_995d
STUDENT=$(ls -t "$ROOT"/*/model_*.pt | head -n 1)
echo "$STUDENT"

# 追加 500 轮
bash train.sh --task Instinct-Composable-Height-DAgger-995D-G1-v0 \
  --headless --num_envs 4096 --resume --load_run "$(basename "$(dirname "$STUDENT")")" \
  --checkpoint "$(basename "$STUDENT")" --max_iterations 500

# 纯学生回放，使用图形会话。技能还可选 up_mirror、down_original、down_mirror
python scripts/composable_parkour/evaluate_height_995.py --checkpoint "$STUDENT" --play up_original
python scripts/composable_parkour/evaluate_height_995.py --checkpoint "$STUDENT" \
  --play loco --direction side_right --loco-surface flat

# 4 个技能和 8 个行走方向各 128 回合。可加 --group skills 或 --group loco
python scripts/composable_parkour/evaluate_height_995.py --checkpoint "$STUDENT" \
  --headless --seed 2027 --episodes 128
```

评测 JSON 默认写入 `logs/composable_parkour/height_995_eval/`。行走支持 `stand`、`forward`、`backward`、`side_left`、`side_right`、`pivot_left`、`pivot_right`、`mixed`，回放另支持 `random`。

## 验证范围

本地通过 8 项新增 CPU 测试和 4 项 Mirror 动作回归测试。仓库检查通过 40 个 Gym 入口、机器人资源和 NPZ 完整性检查。使用仓库真实 Climb58 数据测试复位与参考，另用合成环境、临时教师权重和实际 OnPolicyRunner 完成 8 × 24 步单轮训练、保存、续训加载及纯学生输出对比。该测试模拟了 GPU 显存日志接口。

本机无可用 CUDA、Isaac Sim 运行环境及两份正式权重。云端短测将检查五组有效样本、原生教师动作均值、实际下发动作历史、更新和纯学生加载，并对照真实碰撞体检查扫描。实际成功率和显存需求待云端测量。
