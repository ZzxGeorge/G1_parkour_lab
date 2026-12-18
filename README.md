# G1_parkour_lab

用 Isaac Lab 训练宇树 G1 29DoF 连续完成平地行走、接近箱体、翻越和落地后继续行走。最终策略根据速度指令、本体状态和深度图输出 29 维关节动作。参考动作、教师路由、特权高程图和奖励掩码只在训练时使用。

[安装与验证](docs/setup.md) · [五阶段训练命令](docs/training_pipeline.md) · [奖励与重置](docs/masked_transition.md) · [深度相机](docs/d435i_camera.md) · [动作保持](docs/action_keep.md) · [数据来源](docs/assets.md)

## 训练路线

| 阶段 | 训练内容 | 输出及用途 |
| --- | --- | --- |
| 1 | 分别训练 OmniLoco 和带高程扫描的 Climb58 动作跟踪教师 | 两个独立的教师 checkpoint |
| 2 | 双教师 DAgger | 统一高程图学生，Hist5，3115 维 |
| 3 | 高程图 Masked Transition PPO | 连续越障策略，作为阶段 4 的冻结教师 |
| 4 | 高程图到深度图 DAgger | 深度图学生，单帧本体加四帧深度图，6240 维 |
| 5 | 深度图 Masked Transition PPO | 先预热 critic，再用 PPO 和翻越动作保持约束微调，最终导出 ONNX |

阶段 3 和 5 使用同一套距离切换规则。平地环境占 30%，其余环境让机器人先走近箱体、翻越、再走向目标。翻越参考从动作进度 **12%** 开始。主线不使用 AMP。

## 从这里开始

在项目根目录运行离线检查，仅需 Python 3.11 标准库。

```bash
python scripts/check_repo.py
```

在已按[安装指南](docs/setup.md)准备好的 Linux GPU 环境中，先验证第一位教师能否完成一次短训练。

```bash
python scripts/check_install.py
bash train.sh --task Instinct-Unified-OmniLoco-G1-v0 --headless --num_envs 32 --max_iterations 20
```

完整训练请按[五阶段训练指南](docs/training_pipeline.md)依次选择权重。跨阶段保留 `model_*.pt` 和同次运行的 `params/`。最终的 Play、续训与 ONNX 导出命令也在指南中。

## 目录与开发入口

| 位置 | 用途 |
| --- | --- |
| [train.sh](train.sh) · [play.sh](play.sh) | 加载仓库内两个 Python 包，转发训练、回放和导出参数 |
| [scripts/instinct_rl](scripts/instinct_rl) | 命令行参数、Isaac Sim 启动和 checkpoint 选择 |
| [source/instinctlab](source/instinctlab) | 机器人资产、传感器、Gym 环境、奖励、重置与任务参数 |
| [source/instinct_rl](source/instinct_rl) | DAgger、PPO、编码器、归一化、训练循环与模型迁移 |
| [scripts/tools](scripts/tools) | 转换动作、计算切换距离、检查箱体和读取 D435i 标定 |
| [scripts/tests](scripts/tests) | 无需 Isaac Sim 的 CPU 测试 |
| [docs](docs) | 训练流程、算法、数据和[参考箱碰撞排查](docs/climb58_play_collision/README.md) |

扩展任务时，从[各阶段配置索引](docs/training_pipeline.md#开发入口)找到最接近的环境和 runner，派生配置并注册新的训练与回放 ID。已有的单帧高程图、深度 Hist5、Vault 和早期统一 PPO 变体保留用于对照及兼容旧 checkpoint。

仓库包含主线需要的 G1 资产和动作文件。完整 `php_parkour/` 数据库、训练日志、模型权重、导出包和设备标定留在本地。上游代码、资产归属和可选数据恢复方法见[数据与来源说明](docs/assets.md)。
