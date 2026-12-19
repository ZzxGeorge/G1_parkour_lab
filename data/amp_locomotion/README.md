# G1 Stage 1A 行走参考动作

本目录供 [AMP 行走教师](../../docs/composable_parkour/G1_Stage1A/stage1a_amp.md) 训练使用。共 117 条 50 Hz 轨迹，保留全部 78,459 帧。仅在各条轨迹内部配对，得到 78,342 个相邻状态对。不含地形、越障或起身数据。按当前加载器的持续 0.4 秒标准，原地左转和右转分别有 0 对和 216 对。

## 来源与处理

- `php/` 来自 [PHP Parkour 的 motions-locomotion v1](https://github.com/amazon-far/php_parkour/releases/tag/training-motion-examples-v1)，共 100 条、71,042 帧。原文件的 SHA-256 已与[上游清单](https://github.com/amazon-far/php_parkour/blob/c7c9ce3fc75a8754a7e403c58de3b6933254d01b/release-assets.json)逐项核对。文件名缩为 `cfgXXXX_motion.npz`，用 `numpy.savez_compressed` 无损保留 `joint_pos`（float64，基座位置 3 列、wxyz 四元数 4 列、关节角 29 列）、`joint_names`（Unicode 字符串，无需 pickle）和 `fps`。省略其余字段及配套地形，不能直接替代上游完整训练包。上游的 [LICENSE](../../docs/licenses/php_parkour-LICENSE) 和 [NOTICE](../../docs/licenses/php_parkour-NOTICE) 已随仓库保留。
- `WalkandRun/` 来自 [AMP_mjlab 的同名目录](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/assets/motions/g1/amp/WalkandRun)，共 17 条、7,417 帧，原样保留 `fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w` 和 `body_ang_vel_w`。文件缺少关节名，加载器按目录名识别，并用 G1 Rev10 的正向运动学逐帧校验关节与刚体顺序。所查上游版本中未见明确适用于这 17 条动作的数据许可。

## 校验

[manifest.tsv](manifest.tsv) 按文件列出相对本目录的路径、打包后的 SHA-256、上游原文件名和 SHA-256、帧数。在仓库根目录执行以下 Bash 命令可核对本地文件并审计合并动作库。

```bash
(cd data/amp_locomotion && awk -F '\t' 'NR > 1 {print $2 "  " $1}' manifest.tsv | sha256sum -c -)
python scripts/tools/audit_amp_motions.py --path 'data/amp_locomotion/php;data/amp_locomotion/WalkandRun'
```
