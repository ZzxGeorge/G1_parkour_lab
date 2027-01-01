# Stage 2M.1 · Step35 与 Climb58 联合高程图蒸馏

## 实现与边界

- 新任务 `Instinct-Composable-Stage2M1-Height-DAgger-995D-G1-v0`，纯学生任务在 `G1` 后加 `-Play`。实验目录为 `logs/instinct_rl/g1_composable_stage2m1_dagger_995d/`。
- `composable_stage2m1_cfg.py` 与 `stage2m1_scene.py` 复用 C.2 真实地形、Stage 4A 的无 PPO 事件处理和 Stage 2 高程图。16 个 C.2 尺寸与 12 个 Step35 尺寸合并为 23 个槽。实体厚 0.75 m，仅箱底埋深改变，Step35 的参考高度单独修正一次。每个非平地环境只激活一个箱体。
- `stage2m1_config.py` 在建场前恢复 C.2 的进场及指令设置，入口、高度、尺寸固定 Level 2，UP 用离线 IK，DOWN 用线性修正。独立读取 Step35 教师的实际等级、帧窗、倍率、坐标系与速度约定，日志打印分组成绩和采样范围。`--stage2m1_step35_level 0|1|2` 可显式覆盖。新训练默认路径见下方。
- `stage2m1_step.py` 复用 1B.3 变速缓存、接触判据和四组独立 RSI。`composable_stage2m1.py` 复用 Stage 2 的分组 MSE 和原生教师适配器。`stage2m1_metrics.py` 统计训练中的实际接管、有效监督、MSE、起点、侧别、触发、足部接续和失败原因。旧任务保留原有默认行为。
- `evaluate_stage2m1.py`、`stage2m1_eval.py` 实现分组评测。MuJoCo 沿用 `play_height_995.py` 与 `policy.py`，只加载学生，前进上限 1.2 m/s。未加入跨高度串联训练、Climb76、PPO、视觉或 SDK。任务书写明无需推送，本轮按用户最新要求推送。

## 五组路由

| 固定任务组 | 2048 环境行数 | 有效监督 | 执行 |
|---|---:|---|---|
| LOCO | 819 | C.2，真实 995D | 学生 |
| Climb58 UP / DOWN | 307 / 308 | C.2，接近、执行、恢复和改令全程 | 学生 |
| Step35 UP / DOWN | 307 / 307 | 可靠自然接近用 Fusion 368D，激活后用 Step35 448D | 有标签时按退火概率接管，其余由学生执行 |

学生与冻结 C.2 使用同一原始 995D 输入，各自经过独立冻结 RMS。学生为 995 → 256 → 128 → 128 → 29，ELU，五帧历史记录实发动作。新训练只复制 Actor 和 RMS，重建 Adam。Step35 使用原生参考指令、真实中央 279 条射线和实际边缘状态。Fusion 只看本行地面或真实平台顶面延伸得到的虚拟平面。无标签行不接管、不计损失。各组有效样本独立求均值，权重为 40/15/15/15/15%，空组剔除再归一化。每轮 24 步，4 epochs × 4 minibatches，学习率 1e-4，梯度裁剪 1.0。Step35 接管概率在 2000 轮从 1 降到 0，每 250 轮保存。

Step35 两方向各按复位次数采样 Full / RSI / Natural 为 40/40/20%。Full 采用 UP 670–776、DOWN 765–830，RSI 最晚 751 / 798 帧且至少剩 16 步。Full 和 RSI 分别交替原动作与镜像。速度在 0.4–1.2 m/s 采样，30% 固定 0.8。上台起始看不到平台时屏蔽专属监督。自然接近距入口 1.9–2.7 m 或出口 1.0–1.75 m，短于 1.5 m 的自然下台助走平台换用 3×3 槽并记录 extended。

Natural 触发距离从第 711 / 765 帧读取，约 0.719 / 0.235 m。保留真实前十步速度，按任务书加权计算倍率，用相对足位、足速、膝角和支撑匹配原动作或镜像。法向意图至少 0.15 m/s，朝向余弦至少 0.7，代价不超过 2.5，置信度至少 0.10。最长等 0.20 s，越过触发点 0.12 m 停止匹配。锁定时只改参考，不改物理状态和历史。接近阶段距触发点超过 0.18 m 才允许 Fusion 标签。最近 10 步有标签的执行中学生占比至少一半才归因失败。物理完成和后续 0.5 s 跟令分开计分，短台不强求继续前进。Natural 评测保留未匹配、未启动和早摔的全部试次。

## Linux 服务器

在同一 Bash 会话执行所需段落。三个教师均可用默认路径。保留 Step35 和 Fusion 原训练目录中的 `params/agent.yaml`。Step35 的三份 NPZ 已随仓库提供。

```bash
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
conda activate isaaclab
ROOT="$PWD"
TASK=Instinct-Composable-Stage2M1-Height-DAgger-995D-G1-v0
C2="$ROOT/logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt"
STEP35="$ROOT/logs/instinct_rl/g1_composable_step35_mirror/20270101_171858_Step35Mirror_edge/model_3000.pt"
FUSION="$ROOT/logs/instinct_rl/g1_unified_omni_loco_amp_fusion/20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt"
IK="${IK:-$ROOT/data/composable_parkour/v33b/climb58_up_ik.npz}"
if [ ! -f "$IK" ]; then
  python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
fi
COMMON=(--task "$TASK" --headless --stage2m1_c2_checkpoint "$C2"
        --stage2m1_step35_checkpoint "$STEP35" --stage2m1_fusion_checkpoint "$FUSION"
        --stage2m1_ik_path "$IK")
WANDB=(--logger wandb --log_project_name G1_Stage2M1)
EVAL=scripts/composable_parkour/evaluate_stage2m1.py
```

可选的两轮冒烟检查会打印各组行数并核对初始学生与 C.2 的动作差（上限 1e-5），同时检查第一步历史。

```bash
bash train.sh "${COMMON[@]}" --num_envs 64 --max_iterations 2 \
  --logroot logs/composable_parkour/stage2m1_smoke
```

首次正式训练

```bash
bash train.sh "${COMMON[@]}" --num_envs 2048 --max_iterations 3000 \
  "${WANDB[@]}" --run_name C2_Step35_995D
```

同版本续训从原存档恢复学生、RMS、Adam、教师来源、采样设置、RSI 与接管进度，重新建立仿真回合。路径迁移时可显式重指定教师和 IK 路径。`--max_iterations` 表示追加轮数，以下示例从 3000 到 6000。

```bash
read -r -p "输入 2M.1 学生 model_3000.pt 完整路径: " STUDENT
RUN="$(dirname "$STUDENT")"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$RUN" --checkpoint "$(basename "$STUDENT")" \
  --max_iterations 3000 "${WANDB[@]}" --run_name C2_Step35_continue
```

## 纯学生评测和回放

全量筛查每模型 29 个工况 × 32 个初态。C.2 独立跑对照，1B.3 只跑四个 Full 组。每个模型重置到相同种子，核对机器人、平台和初始观测，每行只结算首局。取消两个对照参数即可只评测学生。

```bash
read -r -p "输入首次 2M.1 训练目录: " RUN
python "$EVAL" --headless --group all --episodes 32 --seed 42 \
  --checkpoint "$RUN/model_1000.pt" "$RUN/model_2000.pt" "$RUN/model_3000.pt" \
  --baseline "$C2" --step35-teacher "$STEP35" \
  --output "logs/evaluation/stage2m1_$(date +%Y%m%d_%H%M%S).json"

STUDENT="$RUN/model_3000.pt"
python "$EVAL" --checkpoint "$STUDENT" --headless --group step35_natural --episodes 32 --seed 42
python "$EVAL" --checkpoint "$STUDENT" --play step35_up_natural
python "$EVAL" --checkpoint "$STUDENT" --play step35_down_mirror
python "$EVAL" --checkpoint "$STUDENT" --play climb58_up
```

分组可选 `loco`、`climb58`、`step35`、`step35_full`、`step35_rsi`、`step35_natural`、`step35_up`、`step35_down`，也接受单工况名。按首个学生存档的 Step35 等级评测，可用 `--step35-level 2` 固定末级。Full 以 1.2 m/s 对应标称倍率，RSI 以 0.8 m/s 诊断，Natural 分 0.4、0.8、1.2 m/s。Climb58 在原高下测标称、短窄、圆弧、改令四种工况，两方向独立。LOCO 测直行偏航、复合转向、横移、后退、原地转、停车、靠边撤令。评测中 Climb58 全部自然起步，不需要 UP IK 文件。

先查 `vs_c2.review_drops` 中下降至少 5 个百分点的工况，扩大配对样本再判定。旧能力相近时按 Natural 上下台较弱方向选候选。Full 高而 Natural 低时先看触发距离、匹配率、有效监督和首脚结果。训练期包含教师接管，不能替代纯学生评测。

Windows 在仓库根目录使用 PowerShell。每次关窗后执行下一条。也可以用 G / T 在地面和台面间复位。

```powershell
conda activate pattern
$Student = Read-Host "输入本地 2M.1 学生 .pt 路径"
$Player = "scripts/sim2sim/play_height_995.py"
python $Player --checkpoint $Student --spawn ground   --platform-height 0.35234731 --speed 1.2
python $Player --checkpoint $Student --spawn platform --platform-height 0.35234731 --speed 1.2
python $Player --checkpoint $Student --spawn ground   --platform-height 0.58584303 --speed 1.2
```

## 本地验证

- Windows CPU 共 38 项通过，含新增 16 项。用真实 Step35 和 Climb58 缓存验证 23 槽几何、局部复位、参考时钟、镜像选侧、物理评分、辅助支撑隔离。用合成物理状态和临时原生维度权重验证首批一致性、冻结、无效行、实发历史、空批、续训、评测配对及独立加载。覆盖旧 Stage 2、1B.3、C.2、4A 和 995D 播放器回归。旧 4A ONNX 测试使用本地补充依赖单独通过。
- 临时 2M.1 存档在本地无窗口 MuJoCo 下分别从 35 cm 地面、35 cm 台面、58 cm 地面运行 5 步。只验证接口。
- 本机没有 Isaac Lab 和三份云端教师权重。未启动正式训练，实际显存、吞吐、教师课程等级、真实权重首批误差与策略能力须在服务器验证。
