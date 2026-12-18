# Climb58 Play 隔轮穿箱排查记录

记录日期：2026-10-21。任务是 `Instinct-Perceptive-Parkour-Climb58-G1-Play-v0`，验证 checkpoint 为 `logs/instinct_rl/g1_parkour_climb58_clip02_shadowing/20261020_185603_g1ParkourClimb58Teacher/model_20000.pt`。本记录只讨论单段 `climb_58_clip_02_retargeted.npz` 的 teacher 播放；Stage II 学生和最终统一策略需要各自评估。

## 现象和结论

原 Play 中第一轮通常正常，第二轮或第四轮有时看起来直接穿进蓝色箱体，随后跌倒。蓝色箱体并没有在重置时失去碰撞：它的位置和高度扫描读数稳定，独立探针可被侧面和顶面挡住。固定种子的对照实验表明，Play 场景里额外生成的**黄色参考箱**与异常轨迹相关。它原来是一个关闭碰撞的运动学 `RigidObjectCfg`；“关闭碰撞”没有让它退出物理场景。我们没有测到黄色箱与受控机器人直接发生接触，因此更准确的解释是额外刚体改变了接触敏感的仿真轨迹，而不是蓝色箱体的碰撞开关被关掉。

最终只对 Climb58 Play 做了如下处理：黄色参考箱保留外观，但改为不带刚体或碰撞属性的 `AssetBaseCfg` 网格；旁边的参考机器人改用没有 URDF `<collision>` 元素的可视版本。受控机器人的 Rev10 URDF、蓝色训练箱、训练配置、动作接口和 checkpoint 均未修改。原 checkpoint 在云端固定 `seed=42` 连续播放六轮，先前的隔轮穿箱现象未再复现。这个结果支持继续使用已训 teacher，不等于完成多种子成功率评估。

## 排查证据

### 本地与云端配置

排查开始时比对了本地和云端 `source/`、`scripts/` 中的 340 个文件：336 个哈希相同。不同的四个文件是两个旧 Vault agent 配置的日志/保存间隔、Parkour 数据 README，以及低台阶 NPZ 中额外的障碍元数据。Climb58 clip 02 NPZ、motion selection、任务配置及受控机器人 URDF 在当时一致；这些差异不能解释 Climb58 的隔轮行为。修复后的 `perceptive_parkour_cfg.py` 已同步到云端，双方 SHA256 均为 `97f685c85871b8a7458c3c2b1a2e88c3736d2d46183cf26dee46b915c435de26`。

### 蓝色箱体的物理探针

- 箱体中心始终约为 `[-0.2822, 0.1224, 0.2558]` m；箱顶约 `0.586` m。重置前后位置一致，高度扫描持续看到 `0.586` m 顶面。
- 球形侧面探针在连续六轮中均被挡在箱面外；脚部从上方落到箱顶时有数百牛顿接触力。训练模式中也能观察到顶面接触。
- 因此，画面中的“穿模”不能仅凭截图解释为蓝色箱体碰撞体周期性消失。`dataset_exhausted` 终止占比高同样不能替代真实接触和越障成功判定。

### 固定种子的 Play 对照

下表使用相同 `seed=42` 和同一 checkpoint；启动时物理参数摘要一致（`physics_hash=2918a88c97a9ea06`）。在最终修改黄色箱之前，参考机器人已经切换为无碰撞可视 URDF。

| Play 场景 | 观察结果 |
| --- | --- |
| 参考机器人、标记、原黄色参考箱全部保留 | 第 1、2 轮正常，第 3 轮失败，第 4 轮正常。 |
| 全部参考可视化移除 | 连续四轮正常。 |
| 只移除参考机器人，保留标记和原黄色参考箱 | 第 2 轮仍失败。 |
| 移除参考机器人和原黄色参考箱，只留标记 | 连续三轮正常。 |
| 最终配置：无碰撞参考机器人、标记、纯可视黄色参考箱 | 连续六轮正常，均运行到 302 步。 |

这些对照将问题范围缩小到 Play 参考箱作为额外刚体加入场景的影响。它们没有证明 PhysX 的具体内部扰动机制，也不能推出所有随机种子都成功。

## 代码改动及适用范围

- [`perceptive_parkour_cfg.py`](../../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/perceptive_parkour_cfg.py)：`G1ParkourClimb58EnvCfg_PLAY` 用 `_visual_reference_box_cfg()` 替换黄色参考箱。网格读取 NPZ 中的 `obstacle_pos`、`obstacle_quat`、`obstacle_size`，按参考机器人偏移放置；`rigid_props` 和 `collision_props` 均为 `None`。蓝色 `vault_box` 仍是运动学、带碰撞的箱体。当前只选一个固定 clip，所以黄色参考箱不需要随重置切换位置；将来扩成多 clip 或随机箱位时，需要同步更新纯可视网格的位姿。
- [`unitree_g1.py`](../../source/instinctlab/instinctlab/assets/unitree_g1.py) 与 [`g1_29dof_rev_1_0_visual.urdf`](../../source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0_visual.urdf)：只用于 Play 参考机器人。可视 URDF 保留原来的 39 个 link 和 38 个 joint，移除 36 个 `<collision>` 元素；受控机器人仍用原 URDF。该参考资产也可能用于其他 Play 任务，尚未对每个任务逐一回归。
- [`play.py`](../../scripts/instinct_rl/play.py)：增加 `--seed`、`--trace_episodes`、`--max_episodes` 和参考可视化开关，便于在相同条件下复现和对照。`--max_episodes` 需与 `--trace_episodes` 及 `--num_envs 1` 一起使用。

## 复现与验收命令

在训练仓库根目录激活 Isaac Lab 环境，把 `CLIMB_RUN` 设为对应的教师运行目录。

```bash
bash play.sh \
  --task Instinct-Perceptive-Parkour-Climb58-G1-Play-v0 \
  --load_run "$CLIMB_RUN" --checkpoint model_20000.pt \
  --num_envs 1 --seed 42 --trace_episodes --max_episodes 6
```

云端此次验证读取的是 `model_20000.pt`，输出保存在 `/tmp/climb58_visual_box_seed42.log`。六轮都在第 302 步结束；第 175 步两脚的 link 高度约 `0.621` m，高于 `0.586` m 的箱顶，脚部接触力约 `161–213` N。脚在箱顶的坐标和接触力是比单独 `episode length` 更直接的验收依据。

后续若再次出现异常，可保持同一 checkpoint 和 `--seed`，先用 `--disable_reference_box` 只隐藏参考箱，再用 `--disable_reference_visualization` 移除全部参考可视化做对照。`--nominal_physics` 可暂时关闭启动时的质量与执行器增益随机化，区分可视场景和随机物理参数的影响；它不是正式评估设置。日志中的 `first_action_max_diff` 和终止步数不能单独作为“穿箱”判据，应同时检查脚/箱位置、接触力和完整落地过程。

## 对训练与 Stage II 的影响

修复位于 Climb58 Play 参考可视化路径，未改变 teacher 训练环境中的受控机器人或蓝色箱体。现有证据不要求因为这次播放现象重训 `model_20000.pt`。正式使用它作为 Stage II 教师前，仍应在多个随机种子下评估独立越障成功、异常接触和落地稳定性，并核对 checkpoint 对应的 `params/agent.yaml`、`params/env.yaml` 与单段 clip 选择。Stage II 的 DAgger 有效样本率和学生闭环成功率是另一组指标，不能从这六轮 teacher Play 直接推断。
