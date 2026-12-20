# G1 Parkour Lab 开发交接

更新于 2026-12-19，供在本地 Windows 仓库接手的下一个 Codex 对话阅读。本文记录已知状态。新任务以用户在新对话中的要求为准。

## 先读这五条

1. **已有基线已经跑通五阶段训练，并导出了 G1 29DoF 深度越障策略。** 主线用 PPO 和 DAgger，未使用 AMP。后续开发应区分已有基线、实验分支和新的需求。
2. **Windows 负责开发，GitHub 同步源码，Linux GPU 云端负责训练。** 本地能看见部分导出包和权重，完整实验目录主要在云端。切换 Git 提交不会切换这些模型。
3. **当前最终模型为 `depth_ppo_30000_exported`。** 高程图教师用 Hist5，最终深度策略用单帧本体和四帧深度图。给部署同学的说明保存在模型包内。
4. **待确认的是云端安装检查。** Git 同步已完成。直接运行 `python scripts/check_install.py` 曾误判 `instinct_rl` 找不到。下文给出复现原因与检查命令，用户尚未反馈加 `-P` 后的云端结果。
5. **Composable Parkour 已在本地独立注册 Stage 1A AMP 训练和回放。** [总路线](docs/composable_parkour/G1_Composable_Parkour_Roadmap_v1.0.md)下的 [v2](docs/composable_parkour/G1_Stage1A/G1_Stage1A_AMP_Locomotion_Codex_v2.md)、[v3](docs/composable_parkour/G1_Stage1A/G1_Stage1A_AMP_Locomotion_Codex_v3.md) 为阶段任务书。[开发报告](docs/composable_parkour/G1_Stage1A/stage1a_amp_report.md)记录实际实现及与任务书的差异。仅读取交接文档无需启动训练。

**分工与优先级**　ChatGPT 负责技术路线、算法设计、实验分析、报告审查和下一阶段任务制定。本地 Codex 负责代码实现、检查、测试和开发报告。用户安排正式训练、观察效果并作关键研究决策。用户明确要求与 Markdown 文档冲突时，按用户要求执行，并在当期开发报告中写明差异。

## 1. 三处工作区

| 位置 | 路径与已知状态 |
| --- | --- |
| Windows 本地 | `D:\大学文件\人形运控\climb\instinct_xu`，PowerShell。目录名仍为 `instinct_xu`。 |
| GitHub | [ZzxGeorge/G1_parkour_lab](https://github.com/ZzxGeorge/G1_parkour_lab)，`origin` 为 `https://github.com/ZzxGeorge/G1_parkour_lab.git`，默认分支 `main`。 |
| Linux 云端 | `/root/gpufree-data/climb/instinct_xu`，Conda 环境 `isaaclab`，解释器 `/opt/conda/envs/isaaclab/bin/python`。用户通过云端终端执行过命令。新对话需要单独确认自己是否有可用的远程连接。 |

本地 `HEAD`、本地 `origin/main` 和 GitHub 实时查询结果一致，均为 [`da29622c778c637ebedaf528617f7fb9d8a68b0b`](https://github.com/ZzxGeorge/G1_parkour_lab/commit/da29622c778c637ebedaf528617f7fb9d8a68b0b)。该提交整理训练说明，并将阶段 3 至 5 的环境比例统一为 50/50。首次提交为 `7b09d40`。开始写本文件前，本地只有上面的 AMP 任务书未跟踪，未发现已跟踪文件的改动。本文也是本地交接文件，未随上述提交发布。

**接手时先核对当前目录与改动。** 以下 Git 命令在本地和云端都可用。

```bash
git status -sb
git remote -v
git branch -vv
git rev-parse HEAD
git log -3 --oneline
```

若 Windows 沙箱报告 Git 目录所有者不一致，可对本仓库单次执行 `git -c safe.directory=D:/大学文件/人形运控/climb/instinct_xu status -sb`。不要为此重新初始化仓库。

### 同步和数据边界

- 日常做法为本地修改、测试、核对差异，按用户要求提交并推送。云端在工作区干净、训练任务允许更新时执行 `git pull --ff-only origin main`。如果云端有独立改动，先看 `git diff` 和未跟踪文件，避免覆盖。发布时按文件暂存，避免把本地任务书和交接文档一起带上。
- 云端原先靠手动同步，后来在原路径接入 Git。用户最后贴出的状态是 `## main...origin/main`，未报告待提交改动。云端精确提交号需用上面的命令再查。本地执行 `git pull` 或 `git push` 不会自动更新云服务器。
- 云端曾创建源码备份 `../instinct_xu_backup_*.tar.gz` 和名为 `cloud-source-before-github-sync` 的 stash。备份排除了 `logs/`、`php_parkour/`、`tmp/`、`.git/`。用 `git stash list` 按名称查找，编号可能变化。旧配置包含 45/55 分组、Depth PPO Play 开噪声及阶段 2 特殊接近箱体回放参数，不宜整体恢复到现行基线。
- 两端的 `logs/`、模型权重、导出包、`php_parkour/`、`.local_archive/` 均由各机器独立保存。GitHub 不备份它们。不要使用 `git clean -fdx` 清理训练目录。云端原来的两个工具归档在 `.local_archive/cloud_before_sync/`，现有脚本在 [scripts/tools](scripts/tools)。
- Windows 的 `php_parkour/` 是单独的 Git 仓库。完整数据保留在本地，主线使用的 NPZ、URDF 和网格已随主仓库提交。数据来源与恢复见 [docs/assets.md](docs/assets.md)。本机 `php_parkour/php-motions-locomotion-v1/` 已有 100 份 `*_motion.npz`，云端是否也有这批原始数据需单独核对。

## 2. 环境和验证

### Windows 本地

之前验证使用 `C:\Users\Z2492\miniconda3\envs\pattern\python.exe`，Python 3.10，CPU PyTorch。该环境适合离线检查。Isaac Lab 训练使用云端 Python 3.11 环境。

```powershell
Set-Location -LiteralPath 'D:\大学文件\人形运控\climb\instinct_xu'
$py = 'C:\Users\Z2492\miniconda3\envs\pattern\python.exe'
& $py -I -S -B scripts/check_repo.py
& $py -B -m unittest discover -s scripts/tests
& $py -B scripts/tools/inspect_masked_transition.py
```

交接基线曾通过 84 项 CPU 测试。`check_repo.py` 覆盖 32 个 Gym 注册、两份 Rev10 URDF、5 个动作选择配置和 11 个 NPZ。新增任务后数字会变。离线检查不覆盖物理接触、GPU 渲染、真实训练或实机表现。

### Linux 云端

用户终端记录为 Python 3.11.15、Isaac Sim 5.1.0.0、Isaac Lab 2.3.2.post1、`isaaclab_assets` 0.2.4、`isaaclab_tasks` 0.11.12。之前用过 RTX 4090，重新分配实例后先检查实际 GPU。

```bash
conda activate isaaclab
cd /root/gpufree-data/climb/instinct_xu
git status -sb
git rev-parse HEAD
nvidia-smi
python scripts/check_repo.py
python -P scripts/check_install.py
```

**上次排查停在最后一条。** 云端 `check_repo.py` 已通过。`instinct_rl` 1.0.2 的 editable 安装成功，但直接执行检查脚本时，`scripts/instinct_rl/` 可能作为同名命名空间包先被找到，导致 `find_spec` 的 `origin` 为空。本地隔离实验复现了这个冲突。Python 3.11 的 `-P` 可避免自动把脚本目录放在搜索路径最前面，也可从仓库根目录运行 `python -m scripts.check_install`。检查脚本本身未改。

如果还报错，先看实际解释器、安装来源及包解析结果。

```bash
python -m pip show instinct_rl
python -P -c "import sys, importlib.util as u; print(sys.executable); print(u.find_spec('instinct_rl'))"
```

期望指向 `/root/gpufree-data/climb/instinct_xu/source/instinct_rl/instinct_rl/__init__.py`。[train.sh](train.sh) 和 [play.sh](play.sh) 会主动把 `source/instinctlab`、`source/instinct_rl` 加入 `PYTHONPATH`。先区分检查脚本的路径问题和实际训练错误。完整安装步骤见 [docs/setup.md](docs/setup.md)。

## 3. 已完成的训练主线

[README](README.md) 讲设计动机、候选创新和消融思路。[训练指南](docs/training_pipeline.md) 包含可复制命令和每个阶段的代码链接。所有策略输出 29 维动作。

| 阶段 | 主线训练 ID | 输入及权重衔接 |
| --- | --- | --- |
| 1A 行走教师 | `Instinct-Unified-OmniLoco-G1-v0` | 623 维，独立 PPO，实验目录 `g1_unified_omni_loco` |
| 1B 翻越教师 | `Instinct-Perceptive-Parkour-Climb58-G1-v0` | 448 维，带高程扫描的 Climb58 全身动作跟踪，使用 clip 02 |
| 2 高程学生 | `Instinct-Unified-Height-Dagger-Hist5-G1-v0` | 双教师 DAgger，学生 3115 维。设置 `STAGE2_LOCO_CHECKPOINT`、`STAGE2_CLIMB58_CHECKPOINT`，Hist5 清除 `STAGE2_STUDENT_INIT_CHECKPOINT` |
| 3 高程统一 PPO | `Instinct-Masked-Transition-PPO-Hist5-G1-v0` | `--init_checkpoint` 传阶段 2 学生，得到 3115 维高程教师 |
| 4 深度学生 | `Instinct-Unified-Depth-Dagger-G1-v0` | `--teacher_checkpoint` 传阶段 3 的 Hist5 教师。学生用单帧本体和四帧深度 |
| 5 深度统一 PPO | `Instinct-Masked-Transition-Depth-PPO-G1-v0` | `--init_checkpoint` 传阶段 4 的深度学生，使用 `ActionKeepPPO` |

### 接续训练时最容易混淆的地方

- 阶段 3 使用 `Masked-Transition-PPO-Hist5`。库中另有早期的 `Unified-Height-PPO` 三组环境和深度 Hist5 变体，切换前先核对任务 ID、观测顺序及 checkpoint。
- 跨阶段使用训练原生 `model_*.pt`，保留同次运行的 `params/agent.yaml` 和 `params/env.yaml`。阶段 2 还检查翻越教师是否选用 `climb_58_clip_02_motion_selection.yaml`。ONNX 用于部署。
- 同阶段续训用 `--resume --load_run <运行目录> --checkpoint <文件名>`，不要同时传 `--init_checkpoint`。`--max_iterations` 是本次追加的迭代数。阶段 2、4 续训仍需教师。阶段 5 恢复已保存的冻结参考、预热进度和优化器状态，旧 checkpoint 需检查 `action_keep_reference`。
- 两次 DAgger 默认前 2000 轮把执行教师动作的概率从 1 降到 0，之后仍对有效状态提供教师标签。阶段 2 两路教师各占一半，先按各自有效样本求平均再等权合并。
- 阶段 3 至 5 默认 `--loco_env_fraction 0.50`。纯 Loco 的零指令概率为 0.30，阶段 1A 原教师为 0.15。Transition 的速度指令恒定为 `[1, 0, 0]`。重置阶段在 Transition 组内按接近、翻越、离开、靠近目标分配 40%、40%、20%、0%。

### 参考时钟与动作保持

- [掩码与重置](docs/masked_transition.md)使用骨盆相对箱体前侧面的有符号距离，单向切换 `loco → climb → loco`。Clip 02 为 363 帧、60 Hz，入口约 −0.988 m，出口约 +1.226 m。走到入口才从进度 12%（0.726 秒）启动参考时钟，中段重置从采样时刻继续。目标在末帧位置前方 2 m，满足到达与落地条件后结束。
- 阶段 5 先冻结 actor、CNN 和探索标准差，仅预热 critic 500 轮。随后恢复自适应 PPO。策略归一化统计保持冻结。
- [动作保持损失](docs/action_keep.md)比较当前 PPO 与冻结阶段 4 策略在同一带噪观测上的动作均值，按完整 minibatch 求平均。仅 climb 样本贡献直接梯度。上箱和下箱相对权重目前均为 1，80% 分界用于分段统计。NPZ 跟踪奖励另行衡量实际姿态和参考的差异。
- 过去观察到 DAgger 下箱较快，PPO 有时能越障但姿态偏离示范。评估时分开看 `Masked/front_goal_rate`、`Masked/loco_failure_rate`、后段关节 RMSE、根位置误差和阶段样本占比。README 中的消融方案尚未形成对照实验结论。

## 4. 代码入口与模型位置

| 改动目标 | 先看哪里 |
| --- | --- |
| 启动、参数解析、加载与导出 | [train.py](scripts/instinct_rl/train.py)、[cli_args.py](scripts/instinct_rl/cli_args.py)、[play.py](scripts/instinct_rl/play.py) |
| 行走教师与新行走任务 | [环境与接口检查](source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_env_cfg.py)、[Gym 注册](source/instinctlab/instinctlab/tasks/locomotion/config/g1/__init__.py)、[PPO 配置](source/instinctlab/instinctlab/tasks/locomotion/config/g1/agents/omni_loco_ppo_cfg.py)、[评测脚本](scripts/instinct_rl/eval_loco_teacher.py) |
| 翻越、蒸馏与统一 PPO | [G1 视觉任务目录](source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1)，环境在 `*_cfg.py`，训练参数在 `agents/`。优先看 `masked_transition_ppo_cfg.py`、`masked_transition_utils.py`、`unified_depth_dagger_cfg.py`、`masked_transition_depth_ppo_cfg.py` |
| 算法与 checkpoint | [algorithms](source/instinct_rl/instinct_rl/algorithms) 下的 `heterogeneous_dagger.py`、`critic_warmup_ppo.py`、`action_keep_ppo.py`，以及 [on_policy_runner.py](source/instinct_rl/instinct_rl/runners/on_policy_runner.py) |
| 相机与时序 | [相机说明](docs/d435i_camera.md)，视觉任务目录中的 `d435i_camera.py`、`depth_timing.py`、`depth_distillation_utils.py`。相机 30 Hz，控制 50 Hz，延迟与随机化为训练假设，未实测逐台标定 |

原 Stage 2 的行走教师观测依次为 `height_scan(527)`、`velocity_command(3)`、`projected_gravity(3)`、`base_ang_vel(3)`、`joint_pos_rel(29)`、`joint_vel(29)`、`last_action(29)`。保留 `OMNI_LOCO_JOINT_ORDER`、默认姿态偏置、动作缩放 1.0、归一化与 50 Hz 控制。新路线 AMP 的 `torso_link` 仅向前扫描 272 点，Actor 输入 368 维。原 Stage 2 固定为 623 维，不能直接替换权重。两条路线的入口和命令见 [Stage 1A 指南](docs/composable_parkour/G1_Stage1A/stage1a_amp.md)。

### 云端训练目录与本地部署包

- 云端运行目录为 `logs/instinct_rl/<experiment_name>/<时间戳及运行名>/`。最终任务对应 `g1_masked_transition_depth_ppo`。先按目录和 `params/` 核对真实 run，同一个模型编号可能存在于多个实验中。
- 保存的配置记录了高程 PPO 13000 → 深度 DAgger 7000 → 深度 PPO 28000 → 续训导出 30000。30000 的配置开启了增强深度域随机化。旧实验的实际超参数以对应的 YAML 为准。
- Windows 本地交付包在 `logs/instinct_rl/depth_ppo_30000_exported/`，含 `README_部署说明.md`、`params/` 和 `exported/`。仓库根目录下没有配套的 C++ 控制端。实机部署和 MuJoCo 验证需要结合实际部署端另行确认。
- NoHist 仍有四帧深度图。训练输入 `96 + 4×32×48 = 6240`。部署用 `0-depth.onnx` 得到 64 维视觉特征，用 `policy_normalizer.npz` 归一化 96 维本体与指令，按本体在前、视觉在后拼接成 160 维送入 `actor.onnx`。不需要高程图、critic、教师或参考时钟。

在云端仓库根目录选好真实运行目录后，可按下例回放。先替换尖括号中的目录名。

```bash
DEPTH_RUN="$PWD/logs/instinct_rl/g1_masked_transition_depth_ppo/<实际运行目录>"
bash play.sh --task Instinct-Masked-Transition-Depth-PPO-G1-Play-v0 \
  --load_run "$DEPTH_RUN" --checkpoint model_30000.pt --num_envs 2
```

两个环境分别用于行走和过渡，可看深度预览、参考骨架与速度箭头。默认 Play 关闭观测噪声与推扰。导出时追加 `--headless --exportonnx`，结果写入该 run 的 `exported/`，再次导出前先保留已有版本。

## 5. 给下一次对话的开场指引

可以直接对新对话说下面这段话，再补充具体任务。

> 请先阅读仓库根目录的 `CODEX_HANDOFF.md`，用 Git 和当前源码核对交接状态，区分 Windows 本地、GitHub 和 Linux 云端。先说明这次任务会涉及哪些文件和实验，再按我接下来的要求处理。保留现有训练记录、基线与未提交工作。请把本地验证、云端实测和待验证结论分开说明。
