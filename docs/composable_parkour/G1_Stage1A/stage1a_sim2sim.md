# G1 Stage 1A · Python MuJoCo 键盘回放

本工具用于检查 [Fusion](stage1a_amp_fusion.md) 和[原 AMP](stage1a_amp.md)（WalkandRun 或 mixed）从 Isaac Lab 到 MuJoCo 的平地迁移。直接读取训练保存的 `model_N.pt` 和其中的观测归一化统计量，不需要导出 ONNX、加载动作库或启动 Isaac Sim。支持当前的 368 维 Actor。五阶段基线、623 维 PPO 和视觉策略不适用。

## 云端启动

在云服务器图形桌面（例如 VNC）的终端里执行。窗口在启动 Python 的机器上显示，仿真主窗口和调速窗口都支持键盘遥控。仅有 SSH 终端时可以先做下面的无窗口检查。

```bash
conda activate isaaclab
cd /root/gpufree-data/climb/instinct_xu
git pull --ff-only origin main
python -m pip install -r scripts/sim2sim/requirements.txt
python scripts/sim2sim/play_mujoco.py
```

安装依赖只需一次。脚本逐一列出以下目录内每次训练保存的最高轮次，输入序号并回车。脚本会打印实际加载的完整路径。命令行不带 `--checkpoint` 时需要交互终端。

- `logs/instinct_rl/g1_unified_omni_loco_amp_fusion/<run>/`
- `logs/instinct_rl/g1_unified_omni_loco_amp/<run>/`

也可以直接指定文件或单次训练目录。目录按 `model_N.pt` 中的数字选取最大轮次。正在训练时，建议指定一个已经写完的文件，以便复现同一轮结果。请只加载可信的训练权重。

```bash
read -r -p '输入 model_N.pt 文件或单次训练目录的路径 > ' CKPT
python scripts/sim2sim/play_mujoco.py --checkpoint "$CKPT" --speed 0.5 --yaw-rate 1.0
```

如果需要与训练环境隔离，可以在单独的 Python 3.10 或 3.11 环境安装上述依赖。策略只用 CPU，可预装兼容的 CPU 版 PyTorch。Windows 本地运行时，在仓库根目录执行相同的两条 `python` 命令即可，权重可以放在任意路径。

## 键盘和画面

图形模式默认打开仿真窗口和独立的 **G1 | Command limits** 调速窗口。拖动滑块或单击轨道设置上限，鼠标放在对应行上滚动一格可微调 0.01。每次修改在下一控制步生效。调整的是发给策略的速度指令，机器人实际速度可能因惯性和跟踪误差超出该值。

| 滑块 | 指令 | 可调范围 | 启动默认值 |
|---|---|---|---|
| X | W 前进、S 后退 | 0～1.50 m/s，后退最多 0.70 m/s | 0.50 m/s |
| Y | A 左移、D 右移 | 0～0.70 m/s | 0.50 m/s |
| Z | Q 左转、E 右转，绕竖直轴的角速度 | 0～1.57 rad/s | 1.00 rad/s |

要边走边调，先点击调速窗口，在该窗口按住运动键，再用鼠标拖动对应滑块。切换窗口时会清空已按住的运动键，需要重新按下。单轴调为 0 可禁用该方向。**Restore** 恢复启动时的 `--speed` 和 `--yaw-rate` 设置。关闭调速窗口只会将其隐藏，按 **L** 可重新打开，当前值保留。无窗口模式仍直接使用 `--command`。

建议先观察零指令站立，再按 `1` 以低速试走。绿箭头是目标平面速度，蓝箭头是骨盆实测平面速度。箭头长度每 0.5 m 对应 1 m/s，接近零时隐藏，原地转向时看左上角的角速度。前后和左右都按骨盆当前朝向定义。

| 操作 | 功能 |
|---|---|
| 按住 W / S | 前进 / 后退 |
| 按住 A / D | 左移 / 右移 |
| 按住 Q / E | 左转 / 右转 |
| 1 / 2 / 3 | 同时将 X、Y 上限设为 0.3 / 0.5 / 1.0 m/s，后退和侧移最多 0.7 m/s。Z 保持不变 |
| L | 隐藏或显示调速窗口 |
| 空格 | 清空运动键并发送零指令，重新按键才继续移动 |
| P | 暂停或继续。两个窗口均失去焦点时自动暂停 |
| R | 重置到初始位姿并清空上一动作和指令，保留速度上限，继续仿真 |
| 主窗口鼠标左键拖动 / 滚轮 | 环绕视角 / 缩放 |
| Esc | 退出 |

可同时按不同方向键，例如 W + Q。松开某个键后，对应指令分量立即归零，机器人仍按策略和惯性运动。默认平移速度 0.5 m/s，转向速度 1 rad/s。`--speed` 范围为 (0, 1.5]，`--yaw-rate` 范围为 (0, 1.57]。图形模式每 20 ms 执行一次控制和绘制，渲染较慢时仿真会按固定物理步长减速。

## 无窗口检查

在同一个终端用前面设置的 `CKPT`。下面先给 2 秒零指令，再给 8 秒前进指令。`--command` 的三个数依次为前向速度、左向速度和左转角速度，单位为 m/s、m/s、rad/s。省略时全为零。

```bash
python scripts/sim2sim/play_mujoco.py --checkpoint "$CKPT" \
  --headless --warmup 2 --seconds 8 --command 0.5 0 0
```

此模式不创建窗口，按仿真时间尽快执行。每秒打印目标速度、实测速度和骨盆高度，最后输出剔除预热后的平均实测速度及其与指令之差。持续时间舍入到 20 ms。骨盆高度低于 0.35 m 或其竖直轴与世界竖直轴的点积小于 0.35 时判为跌倒，图形模式停在现场，按 R 重置。无窗口模式正常完成返回 0，跌倒返回 1，参数或加载错误返回 2。该判据仅用于回放，论文评测仍按各自 Isaac Lab 协议执行。

## 与训练端的对应关系

- `scripts/sim2sim/robot.py` 在内存导入 Git 跟踪的官方 Rev10 URDF 和 35 个 STL。骨盆为自由关节，初始高度 0.7585 m，关节采用 `unitree_g1.py` 的标称姿态，无外力支撑。位置伺服按训练端的 armature、刚度、阻尼及关节力矩上限配置，步长 0.005 s，每 4 个子步更新一次动作。动作目标为 `default_joint_pos + 1.0 × action`，按 `G1_JOINT_ORDER` 映射关节名。
- `scripts/sim2sim/policy.py` 读取 Actor 和冻结的归一化统计量。网络为 368 → 256 → 128 → 128 → 29，隐藏层使用 ELU，确定性输出均值。本工具不运行 Critic 和判别器。
- 观测顺序为前向高程 272、速度指令 3、投影重力 3、骨盆本地角速度 3、相对关节角 29、关节速度 29、上一动作 29。当前地形是无限水平面，16 × 17 条竖直射线等高，每步用 `clip(torso_link.z - ground.z - 0.5, -1, 1)` 精确计算本场景的高程值。扩展到非平地时需要替换为逐点射线查询。
- MuJoCo 使用固定摩擦（`--friction` 默认 0.6）、隐式快速积分和椭圆摩擦锥。这里没有训练时的质量与摩擦随机化、观测噪声、RSI 或随机推力，也没有复刻 PhysX 的关节速度上限和接触求解器。跨仿真器的偏差需要用同一权重和指令实测。

## 本地检查

```bash
python -m unittest discover -s scripts/tests -p 'test_sim2sim*.py' -v
python -I -S scripts/check_repo.py
```

测试包含真实 Runner 保存和回放推理对照、关节和传感器映射、驱动参数、接触、键盘、箭头几何、跌倒退出与重置。MuJoCo 物理测试依赖上面的安装步骤。测试用临时权重只用于验证接口。真实步态与稳定性需要用训练完成的模型评估。
