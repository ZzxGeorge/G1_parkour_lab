# G1 Stage 1A 行走参考动作

[AMP 行走教师](../../docs/composable_parkour/G1_Stage1A/stage1a_amp.md) **只使用 `WalkandRun/`**。17 条 50 Hz 轨迹共 7,417 帧，片内配对得到 7,400 对，合计 148 秒。按连续 0.4 秒的覆盖标准，原地左转和右转分别有 0 对和 216 对。

仓库保留全部 117 条轨迹，方便追溯和离线对比。`php/` 中的 100 条动作不参与训练采样或判别器归一化。旧命令把 `AMP_MOTION_DIR` 设为本目录时，训练自动选取 `WalkandRun/` 子目录。显式 PHP 和混合路径会被训练入口拒绝。

## 来源与处理

- `php/` 来自 [PHP Parkour 的 motions-locomotion v1](https://github.com/amazon-far/php_parkour/releases/tag/training-motion-examples-v1)，共 100 条、71,042 帧。原文件的 SHA-256 已与[上游清单](https://github.com/amazon-far/php_parkour/blob/c7c9ce3fc75a8754a7e403c58de3b6933254d01b/release-assets.json)逐项核对。文件名缩为 `cfgXXXX_motion.npz`，用 `numpy.savez_compressed` 无损保留 `joint_pos`（float64，基座位置 3 列、wxyz 四元数 4 列、关节角 29 列）、`joint_names`（Unicode 字符串，无需 pickle）和 `fps`。省略其余字段及配套地形，不能直接替代上游完整训练包。上游的 [LICENSE](../../docs/licenses/php_parkour-LICENSE) 和 [NOTICE](../../docs/licenses/php_parkour-NOTICE) 已随仓库保留。
- `WalkandRun/` 来自 [AMP_mjlab 的同名目录](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/assets/motions/g1/amp/WalkandRun)，共 17 条、7,417 帧，原样保留 `fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w` 和 `body_ang_vel_w`。文件缺少关节名，加载器按目录名识别，并用 G1 Rev10 的正向运动学逐帧校验关节与刚体顺序。所查上游版本中未见明确适用于这 17 条动作的数据许可。

## 本地 3D 回放

在仓库根目录用装有 NumPy 和 PyTorch 的 Python 环境运行。生成后浏览器会自动打开离线网页，后续可以直接双击 HTML 文件，无需 Isaac Sim、网络或服务器。

```powershell
# 当前训练数据，默认生成 output/amp_motions.html
python scripts/tools/visualize_amp_motions.py

# 离线对比全部 117 条动作
python scripts/tools/visualize_amp_motions.py data/amp_locomotion --output output/amp_archive.html

# 单条动作，从第一帧暂停，生成 output/cfg0003_motion.html
python scripts/tools/visualize_amp_motions.py data/amp_locomotion/php/cfg0003_motion.npz --paused
```

可以指定目录、单条 NPZ，或用 `--path` 传入引号包围的分号分隔路径。省略路径时优先读取环境变量 `AMP_MOTION_DIR`。可用 `--output` 指定另一个 HTML 文件，用 `--no-open` 只生成文件。无关节名的 WalkandRun 文件需保留在同名目录中。

左侧按文件名或动作标签搜索。空格播放或暂停，左右方向键逐帧，P / N 切换动作。拖动旋转视角，滚轮缩放，R 复位。关闭“跟随”可看全程轨迹。支持 WebGL 2 的浏览器显示 G1 Rev10 网格，其他情况使用骨架回放。

页面按原始帧率回放参考姿态。绿色轨迹为骨盆在水平面的投影，速度由相邻位置差分估算。PHP 标签来自上游文件名，概括整条动作。画面没有物理仿真或接触判定。

## 校验

[manifest.tsv](manifest.tsv) 按文件列出相对本目录的路径、打包后的 SHA-256、上游原文件名和 SHA-256、帧数。在仓库根目录执行以下 Bash 命令可核对归档和当前训练数据。

```bash
(cd data/amp_locomotion && awk -F '\t' 'NR > 1 {print $2 "  " $1}' manifest.tsv | sha256sum -c -)
python scripts/tools/audit_amp_motions.py
# 仅供离线复核旧混合库
python scripts/tools/audit_amp_motions.py --path data/amp_locomotion
```
