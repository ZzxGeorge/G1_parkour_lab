# 安装与验证

## 训练环境

项目训练记录中的组合为 Linux、Python 3.11、Isaac Sim 5.1.0、Isaac Lab 2.3.2.post1 和 PyTorch 2.7.0+cu128。需要支持仿真和相机渲染的 NVIDIA GPU。已有可用环境时可直接安装本仓库的两个包。新环境先按 [Isaac Lab v2.3.2 安装指南](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/index.html) 准备模拟器、Isaac Lab 及配套扩展。

```bash
git clone https://github.com/ZzxGeorge/G1_parkour_lab.git
cd G1_parkour_lab
python -m pip install -e ./source/instinct_rl -e ./source/instinctlab
python scripts/check_install.py
```

使用 W&B 记录训练时安装 `python -m pip install wandb`，在启动命令上加 `--logger wandb --log_project_name <项目名>`。使用 TensorBoard 时可以省略 W&B 的安装和登录。

已配好所有依赖、希望保留原仿真环境版本时，可将安装命令改为 `python -m pip install --no-deps -e ./source/instinct_rl -e ./source/instinctlab`。如果环境中已有同名包，请检查 `check_install.py` 打印的两条路径都指向本仓库的 `source/`。`train.sh` 和 `play.sh` 会自动将本地源码加入 `PYTHONPATH`。

## 分层验证

| 命令 | 运行条件与检查范围 |
| --- | --- |
| `python scripts/check_repo.py` | 仅标准库。检查 Python 语法、Gym 注册、两个 Rev10 URDF 的网格、动作选择文件和 NPZ 完整性 |
| `python scripts/tools/inspect_masked_transition.py` | NumPy。由实际 NPZ 和 URDF 计算翻越入口、出口和目标 |
| `python -m unittest discover -s scripts/tests` | CPU。覆盖掩码、相机时序与投影、蒸馏、checkpoint 迁移、PPO 更新、预热与动作保持 |
| `python scripts/check_install.py` | 训练机。检查仿真包、源码路径和 CUDA 可见性 |
| [短训练与回放](training_pipeline.md) | 在 GPU 上分别验证物理接触、渲染、观测维度和训练更新 |

仅做算法开发时，可以在单独的 Python 环境运行前三项。下列安装命令仅供 CPU 环境使用，避免影响训练机上的 CUDA 版 PyTorch。

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy PyYAML
python scripts/check_repo.py
python scripts/tools/inspect_masked_transition.py
python -m unittest discover -s scripts/tests
```

## 修改代码后

- 调整箱体或动作时，先运行距离检查，再用 Play 查看参考动作和接触。`scripts/tools/convert_parkour_motions.py` 会在原目录重写转换后的 NPZ，已有动作可直接使用。
- 新增任务时给训练和 Play 分配各自的 Gym ID。变更主线时同步更新 `scripts/check_repo.py` 的 `PIPELINE` 和[训练指南](training_pipeline.md)。
- 修改观测、归一化或相机历史时，核对上下游 checkpoint 的字段顺序和维度，并在导出后对比同一输入的 PyTorch 与 ONNX 输出。
