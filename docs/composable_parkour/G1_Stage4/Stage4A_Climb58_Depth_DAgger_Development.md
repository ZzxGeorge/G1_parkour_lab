# Stage 4A · Climb58 单先验深度 DAgger

2026-12-30 · [开发任务书](G1_Stage4A_Climb58_Depth_DAgger_Codex.md)

## 训练与部署

- `composable_depth_stage4a_cfg.py`、`agents/instinct_rl_composable_depth_stage4a_cfg.py` 与 G1 注册表新增独立训练和 Play 任务。沿用 C.2 的 G1 Rev10、29 维默认关节偏置、单位动作缩放、PD、200 Hz 物理和 50 Hz 控制。单卡默认 128 环境。为隔离相邻相机视野，环境间距设为 56 m。PhysX 接触与接触片缓冲上限设为 2²² 和 2¹⁷，给 RTX 留显存。
- LOCO / UP / DOWN 固定分组 40% / 30% / 30%。首个 reset 前进场、高度和尺寸均固定在 Level 2。技能起点 NATURAL / NEAR / REF 占 85% / 5% / 10%。UP 保留 IK，DOWN 用支撑面线性修正。16 个实体槽按固定、只变长、只变宽、双轴各 10% / 15% / 15% / 60% 采样。UP 高 0.47–0.66 m，DOWN 高 0.45–0.70 m，高度采样保留 H₀、全区间和两端。复用 C.2 进场、撤令、重启、CORE 改令、短平台可行性和恢复后跟令逻辑。
- 从 `v3_stage3.py` 与 `v31_metrics.py` 提取共享的物理事件和接触锁存。Stage 4A 每拍只结算一次，不更新 PPO 奖励、课程或 AMP。物理终止后、自动复位前保存统计。原任务沿用原奖励和统计路径。
- `composable_depth_dagger.py` 继承已有 DAgger 的标注流程、逐环境接管和 rollout 更新。`depth_stage4a.py` 从 C.2 完整存档中仅取 Actor 和 policy RMS，冻结推理，存档记录路径、轮次和 Actor/RMS 摘要。学生 CNN、MLP、RMS 和 Adam 从零初始化。唯一损失为全部访问样本的 29 维动作均值 MSE。前 2000 轮接管概率从 1 线性降至 0，后续保持在线标注。24 步、4 epochs、4 minibatches、学习率 3e-4、梯度范数上限 1，每 250 轮存档。
- 教师接收真实 527 维高程图与共享的 468 维输入。学生只接收实时指令 3 维、逐项由旧到新的五帧本体和实发动作 465 维、四帧深度 6144 维。RMS 只处理前 468 维。继承原 16/32/64 通道 ELU 卷积，将 64 维图像特征接在 468 维之后，MLP 为 532 → 256 → 128 → 128 → 29。
- `depth_timing.py` 增加按控制步采样的历史。D435i 使用 torso 实际位姿、原标称 87° × 58° 投影和光轴 Z，超出 0.3–3.0 m 或无效像素映射为远端。训练 30 Hz 绝对时钟、0–40 ms 基础延迟、±5 ms 抖动、1% 丢帧、0.01 m 像素噪声、1% 像素丢失。Play 固定 20 ms。13 个控制步缓存每拍已送达的最新图像，取 [12,6,2,0]，仅四张图进入 rollout。局部 reset 清该行队列并以新图预填，换令与恢复不清历史。
- `scripts/sim2sim/depth_robot.py` 用 `mj_multiRay` 在物理子步按期查询实际场景和机器人可见几何，射线距离转光轴 Z，复用投影、时序及预处理。独立学生可直接加载原生 .pt 或含元数据的 TorchScript .jit。MuJoCo 不需要教师、IK、AMP 或 Isaac。评测需要仓库 clip_02 的平台元数据。

## 服务器命令

在已同步本次代码并激活 Isaac Lab 环境后执行。IK 缓存沿用 C.2。

```bash
cd /root/gpufree-data/climb/instinct_xu
TASK=Instinct-Composable-Stage4A-Depth-DAgger-6612D-G1-v0
PLAY=Instinct-Composable-Stage4A-Depth-DAgger-6612D-G1-Play-v0
TEACHER="$PWD/logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt"
IK="$PWD/data/composable_parkour/v33b/climb58_up_ik.npz"
RUNS="$PWD/logs/instinct_rl/g1_composable_stage4a_depth_dagger_6612d"
test -f "$IK" || python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
```

### 两轮冒烟

```bash
bash train.sh --task "$TASK" --headless --num_envs 16 --max_iterations 2 \
  --run_name smoke --logger tensorboard --teacher_checkpoint "$TEACHER" \
  "env.v3.reference.ik_path=$IK"
```

检查 `model_2.pt`、有限的 `Loss/distillation_loss`、`Distill/rollin_rate` 接近 1，`Distill/depth_age_ms`、`distinct_frames`、`far_pixel_fraction` 有合理变化。首次动作后核对教师与学生的原始共享输入。两轮可能没有完整回合，判断恢复率前先看 `training_cross_episodes`。

### 正式首训

```bash
bash train.sh --task "$TASK" --headless --num_envs 128 --max_iterations 3000 \
  --logger wandb --teacher_checkpoint "$TEACHER" "env.v3.reference.ik_path=$IK"
```

短时深度消融可在新训练命令追加 `'env.depth_taps=[3,2,1,0]'`。监控 `Perf/total_fps`、`Distill/peak_allocated_GiB`（PyTorch 峰值，RTX 总占用另看 nvidia-smi）、`Distill/{loco,up,down}/action_mse`、上下台各阶段的 `approach_mse`、`core_mse`、`post_mse` 和样本数。训练恢复及成功率以已结束且需要翻越的回合为分母，含接管轨迹。阶段决策使用下方纯学生闭环评测。

### 选择学生与续训

```bash
ls -dt "$RUNS"/*/
read -r -p '输入学生 model_N.pt 完整路径 > ' STUDENT
```

同版续训会恢复学生、RMS、Adam、相机配置、教师来源、累计轮次和接管进度。下面追加 500 轮。若教师文件移位，追加 `--teacher_checkpoint "$TEACHER"` 指向同一组 Actor/RMS。

```bash
bash train.sh --task "$TASK" --headless --num_envs 128 --logger wandb \
  --resume --load_run "$(dirname "$STUDENT")" --checkpoint "$(basename "$STUDENT")" \
  --max_iterations 500 "env.v3.reference.ik_path=$IK"
```

### Isaac 纯学生回放、独立导出与 MuJoCo

```bash
bash play.sh --task "$PLAY" --checkpoint "$STUDENT" --num_envs 1 --play_group up --show_depth_camera

# ONNX, CPU only
bash play.sh --task "$PLAY" --checkpoint "$STUDENT" --exportonnx

# TorchScript for the existing MuJoCo player
python scripts/composable_parkour/export_depth_6612.py --checkpoint "$STUDENT"
JIT="$(dirname "$STUDENT")/exported/$(basename "$STUDENT" .pt).jit"

python scripts/sim2sim/play_depth_6612.py --checkpoint "$JIT" --spawn ground \
  --platform-length 3 --platform-width 3 --platform-height 0.585843027 \
  --speed 0.8 --show-depth-camera
```

Stage 4A 的 `--exportonnx` 在导入 Isaac Sim 前于 CPU 上运行。可直接指定 checkpoint，或使用 `--load_run 运行目录 --checkpoint model_N.pt`。仅指定目录时选择轮数最大的模型。导出器检查 ONNX 图，并用 ONNX Runtime 或 ONNX 自带参考实现对比 PyTorch 动作输出，通过后写入运行目录下的 `exported/model_N.onnx` 和同名 JSON。

ONNX 使用 opset 17，输入 `obs` 为 float32 的 `[N, 6612]`，输出 `actions` 为 `[N, 29]` 关节偏移。模型内置前 468 维的归一化、深度 CNN 和 Actor。部署端按 JSON 构造历史与四帧预处理深度图，无需再次做本体归一化。控制目标为默认关节角加上输出偏移。

Isaac 的 `--play_group` 也可选 `loco`、`down`、`all`，混合组建议至少 6 环境。Play 用自然起点，不创建高程观测或教师。TorchScript 文件内嵌模型、归一化与部署信息，另存同名 JSON。MuJoCo 可直接传 `"$STUDENT"`。W/S 前后，A/D 侧移，Q/E 转向，空格停车，L 调限速，P 暂停，R 复位，G/T 切换地面或台面。无桌面可把 `--show-depth-camera` 换为 `--headless --command 0.8 0 0 --seconds 5`。

### 配对筛查与完整 E7 复核

```bash
python scripts/sim2sim/eval_stage4a.py --checkpoint "$STUDENT" --teacher_checkpoint "$TEACHER" \
  --trials 20 --seed 42 --workers 8

python scripts/sim2sim/eval_stage4a.py --checkpoint "$STUDENT" --teacher_checkpoint "$TEACHER" \
  --suite e7 --full-e7 --trials 20 --seed 43 --workers 8
```

省略 `--teacher_checkpoint` 即独立学生评测。首轮每模型 34 个地形工况 × 20 个起点，加 6 条固定平地测试，共 686 条。覆盖 3×3、1×3、原箱的 UP 停车、DOWN 前进与连续通过，0.85×3 停车和 L₀×3 通过，C1 四分支、C2 双向撤令与动作承诺、0.50/H₀/0.65 的 E7 九格。第二条用新种子复核完整 7×7 高度组合。结果在 `logs/generalization_eval/stage4a/<时间戳>/`。查看 `summary.md`、`summary.csv`、`paired_trials.csv` 和各模型逐条记录，重点比较同起点停车与通过均成功、条件分母、共同失败、学生新增失败及挽回。

## 验证范围

12 项新增 CPU 测试通过，覆盖教师批量输出与原播放器对齐、MSE、接管与续训、CNN 更新、部署输出、时间采样、局部复位、真实动作缓存与物理事件、MuJoCo 遮挡、配对与统计。相关旧任务回归通过。使用测试权重完成原生和导出模型各 20 步 MuJoCo 回放，双进程跑通 80 条配对记录，另以 .jit 独立执行 6 条平地测试。用本地 Isaac Lab 配置工具及模拟依赖检查配置实例化。

本机无可用的 Isaac Sim、CUDA 和正式 C.2 权重。RTX 上的相机朝向、激活平台与手部遮挡、局部复位渲染、图形预览、真实显存及吞吐待服务器验证。没有启动长训或 Stage 5。
