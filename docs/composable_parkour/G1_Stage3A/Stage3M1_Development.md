# Stage 3M.1 · Step35 与 Climb58 联合高程图 PPO

[开发任务书](G1_Stage3M1_Step35_Climb58_PPO_Codex.md) · [2M.1 记录](../G1_Stage2/G1_Stage2M1_Step35_Climb58_DAgger_开发记录.md) · [V3.3-C.2 记录](Stage3_V33C2_Development.md)

## 训练和部署

- 训练任务 `Instinct-Composable-Stage3M1-PPO-995D-G1-v0`，纯学生任务 `Instinct-Composable-Stage3M1-PPO-995D-G1-Play-v0`。日志写到 `logs/instinct_rl/g1_composable_stage3m1_ppo_995d/`。
- 首次用 2M.1 的 Actor、冻结 policy RMS 和 Step35 参考约定。C.2 提供冻结的 Climb58 BC 参考及 RMS、成功 UP 回放、Fusion 教师及 RMS、奖励表、判别器与 Adam。首次重建 Critic、critic RMS、PPO Adam、探索标准差和统计。第一批用相同原始观测对比两份独立推理，最大绝对差上限 1e-5。
- 2048 环境，3000 轮含 300 轮 Critic 预热，预热学习率 1e-4。预热期保留策略采样，冻结 Actor、std 与判别器。之后固定 1e-5，24 步，3 epochs × 4 minibatches，clip 0.15、γ 0.99、λ 0.95、梯度裁剪 1、熵系数 0.0005、std 0.10 下限 0.03。每 100 轮存档。旧三组最优模型选择不用于五组。
- 一个 995D Actor，527 维真实高程图、3 维实时指令、465 维五帧本体和实发动作历史。部署只加载 Actor 和 RMS，ELU 256/128/128，29 维输出，目标角为默认角加实发动作。Critic 另见边缘真值、任务、接触、阶段和时钟。无 Step35 教师网络、技能路由器或部署端改令。

| 固定组 | LOCO | Climb58 UP | Climb58 DOWN | Step35 UP | Step35 DOWN |
|---|---:|---:|---:|---:|---:|
| 默认比例 | 30% | 15% | 15% | 20% | 20% |
| 2048 行 | 614 | 308 | 307 | 409 | 410 |
| 手动均衡续训 | 614 | 359 | 358 | 359 | 358 |

`env.task_fractions` 是唯一的比例入口。建场前按显式参数、同版存档、首次默认值的优先级解析，累计边界取整。各组在所有时间步内独立归一化优势，保留自然样本数。修改比例重开评测窗口，保留迭代、预热、优化器、RMS、AMP、冻结监督和四组 RSI 分箱统计。下次续训继承最新比例。仿真中的半截回合、逐行时钟、接触和 AMP 历史重新建立。没有自动比例课程。

## 动作与奖励

共享 23 个实体槽及真实扫描。C.2 三组独立处理前缀行，保留 Level 2 入口、高度、尺寸，UP 0.47–0.66 m 用 IK，DOWN 0.45–0.70 m 用线性修正。Step35 后缀行使用独立局部 ID 与 1B.3 IK，12 槽，H35 ±0.04 m、yaw ±45°、横移 ±0.10 m。每方向复位按 Full / RSI / Natural = 15/15/70%。Full 从 670 / 765 起，RSI 最晚 751 / 798，至少剩 16 步。Natural 只在有效意图、朝向及横向范围内按 0.719 / 0.235 m 触发。用入场前 10 拍实际速度和法向指令确定倍率，仅在 711 / 765 选一次左右模板。代价与置信度只记录。时钟按 60 Hz 源帧、50 Hz 控制推进，末帧 776 / 830。

| 阶段 | 结算 |
|---|---|
| APPROACH、FOLLOW | Fusion 行走项 × 0.70 × dt，有效四帧的 AMP 由 PPO 加一次，可靠行走用 Fusion Walk BC。 |
| ALIGN | 1.35 / 0.80 m 起平滑放宽。仅法向正超速的平方项按 1−0.6β 调制。姿态、摆脚、低速腾空和其他塑形项按现有启用项映射，AMP 乘 1−0.8β，Walk BC 分子乘 0.5(1−β)，分母保持有效行数。撤令撤销调制。 |
| CORE | 每步 dt × (1.5 × 七项跟踪分 + C.2 动作变化、关节限位与功率正则)。上下台仅双踝混合边缘 x/z 误差，系数 0.5。保留真实改令。无行走、AMP、Walk BC 或技能 BC。 |
| RECOVERY | 参考耗尽后关闭跟踪，仅保留正则与事件，宽限 0.5 s。首次物理恢复 +1，跌倒、错误越边或执行超时 −1，同拍互斥。恢复的下一拍才接管行走。 |

Step35 分开记录双脚先后承重的物理完成、稳定接管和尾窗跟令。ALIGN、CORE、RECOVERY 中手腕或膝部垂直力 >30 N 连续两拍即失败，单独触发没有 −1、恢复加分或超时 bootstrap。ALIGN 排除同一手膝接触的重复惩罚。短台在起步前估计跟令空间，用停车或转向替代放不下的计划，确实无空间单列。只有实际执行过的参考段回填 RSI。Climb58 原手膝许可不变，技能 BC 0.50/0.25、成功 UP 回放 0.25 只用于原技能。

**实现取舍**　C.2 的 Fusion 奖励表没有独立骨盆高度项，因此不会额外创建高度奖励。旧 2M.1 的等待和置信度参数仍可出现在继承的配置中，3M.1 不使用它们。Step35 普通跟令观察 0.5 s、转向 1 s，尾窗 0.25 s。训练中仅复用一遍 Fusion 物理项计算。自动化评测统一重跑新口径，不把旧版的跟令数据当成新版恢复率。

## 实现位置与监控

- `config/g1/composable_stage3m1_cfg.py`、`agents/instinct_rl_stage3m1_cfg.py` 和任务注册接入 Isaac。2M.1 仅抽出评测计划工厂，`joint_walk.py` 增加可选调制入口。
- `instinct_rl/composable_parkour/stage3m1*.py` 负责建场配置、分组、状态机、指令、跟踪、奖励、统计与评测。`algorithms/composable_stage3m1_ppo.py`、原 Joint/V31/V32 的分组与 Walk BC 接口、`joint_learner.py`、Runner 和 `train.py` 处理初始化、PPO、存档和续训。
- `scripts/composable_parkour/evaluate_stage3m1.py` 支持多个学生和 2M.1 对照。全量共 37 工况 × 32 次，包括 LOCO 7、Climb58 8、Step35 主要 14、额外撤令及改令 8。核对初态、地形、起帧和首帧观测，输出 JSON。MuJoCo 沿用 `scripts/sim2sim/play_height_995.py` 和 `policy.py`。
- 优先看 `Stage3M1/Step35/{up,down}/Natural/` 的 `attempts`、`trigger_rate`、`second_given_first`、`completion_rate`、`last500_recovery`、`follow_success_rate`、`follow_given_space`、`aux_support_rate`。主分母含早摔和未启动，撤令任务分列。对照 Full/RSI、旧技能和航向误差。60% 只作人工判断参考。

## 云端命令

在有本次代码的 Linux 仓库中执行。每次新终端先执行公共设置。

```bash
conda activate isaaclab
ROOT=/root/gpufree-data/climb/instinct_xu
cd "$ROOT"
export G1_FUSION_MANIFEST="$ROOT/data/amp_fusion/v1/manifest.json"
TASK=Instinct-Composable-Stage3M1-PPO-995D-G1-v0
INIT="$ROOT/logs/instinct_rl/g1_composable_stage2m1_dagger_995d/20270102_000315_Stage2M1_995D_C2_Step35_995D/model_10000.pt"
C2="$ROOT/logs/instinct_rl/g1_composable_stage3_v33c2_ppo_995d/20261229_192738_Stage3V33C2_995D_finetune/model_3000.pt"
IK="$ROOT/data/composable_parkour/v33b/climb58_up_ik.npz"
START=(--task "$TASK" --headless --init_checkpoint "$INIT" --stage3m1_c2_checkpoint "$C2" "env.v3.reference.ik_path=$IK")
LOG=(--logger wandb --log_project_name G1_Stage3M1)
```

首次训练前保留 C.2 使用的 IK 文件。如缺少，先生成。短跑可选。

```bash
if [ ! -f "$IK" ]; then
  python scripts/composable_parkour/build_v33b_up_ik.py --output "$IK"
fi
bash train.sh "${START[@]}" --num_envs 128 --max_iterations 3 --logger tensorboard \
  --logroot logs/composable_parkour/stage3m1_smoke agent.algorithm.critic_warmup_iterations=1
```

正式首训使用原始 2M.1，不从短跑续训。

```bash
bash train.sh "${START[@]}" "${LOG[@]}" --num_envs 2048 --max_iterations 3000 \
  --run_name Step35_Climb58_from_2M1 'env.task_fractions=[0.30,0.15,0.15,0.20,0.20]'
```

续训准备。只需所选 3M.1 存档和原有动作资产，无需重新读取 INIT 与 C2。

```bash
read -r -p '3M.1 存档绝对路径 > ' CKPT
CONT=(--task "$TASK" --headless --num_envs 2048 --resume --load_run "$(dirname "$CKPT")" --checkpoint "$(basename "$CKPT")")
```

以下两条二选一，均追加 1000 轮。

```bash
bash train.sh "${CONT[@]}" "${LOG[@]}" --max_iterations 1000 --run_name continue_3m1
```

```bash
bash train.sh "${CONT[@]}" "${LOG[@]}" --max_iterations 1000 --run_name balance_3m1 \
  'env.task_fractions=[0.30,0.175,0.175,0.175,0.175]'
```

配对评测，可在 `--checkpoint` 后追加其他学生路径。分组选 `step35_main`、`step35_checks`、`step35`、`climb58` 或 `loco`。

```bash
read -r -p '待评测 3M.1 存档绝对路径 > ' STUDENT
EVAL=scripts/composable_parkour/evaluate_stage3m1.py
python "$EVAL" --headless --group all --baseline "$INIT" --checkpoint "$STUDENT" \
  --episodes 32 --seed 42 --output "logs/evaluation/stage3m1_$(date +%Y%m%d_%H%M%S).json"
```

带图形桌面时可单项回放。

```bash
python "$EVAL" --checkpoint "$STUDENT" --play step35_up_natural
python "$EVAL" --checkpoint "$STUDENT" --play step35_down_turn
```

## Windows MuJoCo

在本机仓库根目录用 PowerShell，选一条运行。当前 pattern 环境通过仓库内已有的 tmp/mj_local 加载 MuJoCo。

```powershell
$Py = "$HOME\miniconda3\envs\pattern\python.exe"
$env:PYTHONPATH = "$PWD\tmp\mj_local;$PWD\source\instinct_rl;$env:PYTHONPATH"
$Student = Read-Host "本地 3M.1 学生 .pt 路径"
$Player = "scripts/sim2sim/play_height_995.py"
& $Py $Player --checkpoint $Student --spawn ground   --platform-height 0.35234731 --speed 1.2
& $Py $Player --checkpoint $Student --spawn platform --platform-height 0.35234731 --speed 1.2
& $Py $Player --checkpoint $Student --spawn ground   --platform-height 0.58584303 --speed 1.2
& $Py $Player --checkpoint $Student --spawn platform --platform-height 0.58584303 --speed 1.2
```

## 本地验证

- 新增 `scripts/tests/test_stage3m1_{scene,step,ppo,eval}.py` 共 21 项通过。真实 Climb58、Step35 参考及 Fusion 动作库配合合成物理状态或权重，覆盖分组与空组、局部复位、旧奖励对照、变速和切换、接触终止、辅助损失、统计、成对评测和存档。另通过原路线算法、场景、评测与播放器回归 52 项。
- 小型合成存档首批确定性动作最大差为 0。2 轮预热后做 1 轮 PPO，均衡改配比后再训练并保存，验证下次继承和显式改回。MuJoCo 3.3.7 用合成权重跑过 35 cm 地面、台面和 58 cm 地面各 5 步，只确认接口。
- 未启动 Isaac Lab 或正式训练。云端真实存档首批误差、PhysX 碰撞、高程图、显存与吞吐及实际成功率待验证。
