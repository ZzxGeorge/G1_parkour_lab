# Stage 1A Fusion 动作包

[运行说明](../../docs/composable_parkour/G1_Stage1A/stage1a_amp_fusion.md) · [实测审计](v1/audit.json) · [清单与拒绝明细](v1/manifest.json)

训练只读 `v1/manifest.json` 与同目录的 `poses.npz`。在仓库根目录设置 `export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"`。Git 中的文件是实体数据，无需另行拉取 LFS。训练、回放和评测无需安装 PyArrow。重新制备时使用新输出目录。

## 来源与归属

- WR 复用 [现有 17 条 WalkandRun](../amp_locomotion/WalkandRun)，上游为 [ccrpRepo/AMP_mjlab 6c7a294](https://github.com/ccrpRepo/AMP_mjlab/tree/6c7a2947fccc973e4af8e6d90e550400f1b6fcfc/src/assets/motions/g1/amp/WalkandRun)。保留原始 NPZ，逐文件 SHA-256 在清单内。旧路线的 PHP 动作未参与 Fusion。
- MotionDecode data from Chingmu / CMRobot. 原始项目与引用见 [MotionDecode 数据卡](https://huggingface.co/datasets/CMRobot/MotionDecode)。MD 取自 [zitongbai/legged_lab 4a51f6b 的 G1 50 Hz 选段](https://github.com/zitongbai/legged_lab/tree/4a51f6b37547e84de53f6a430c76b940c09fb01c/datasets/lerobotv3_data/g1_amp_motiondecode_50hz)。保留[上游说明](motiondecode/README.md)以及转换需要的两份输入，仅包含该选段。原 CSV 的片段区间和动作标识见上游说明及清单。
- Legged Lab 提供 [Apache-2.0](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/LICENCE) 和 [BSD-3-Clause](https://github.com/zitongbai/legged_lab/blob/4a51f6b37547e84de53f6a430c76b940c09fb01c/LICENSE-BSD-3-Clause) 代码许可文件。本实现借鉴算法思路，沿用本仓库的执行框架。上述代码许可不能直接用来判断动作数据的授权范围。核查的 WR 和 MD 发布页未明确给出覆盖这些文件的独立再分发许可。本仓库保留原始来源和权利归属，后续再发布或商用前请向数据方确认适用条款，论文请同时注明数据和选段来源。

| MD 输入 | 字节 | SHA-256 |
|---|---:|---|
| `motiondecode/meta/info.json` | 4097 | `cb7a7742a9e934124060de103a5d79fc3f7e0c4c67a4c58cc28020bc7c20b286` |
| `motiondecode/data/chunk-000/file-000.parquet` | 8431196 | `afd35359c407f894f9920656b9f45c72cd944656747fd34ac4a99e0bad045bb2` |

## 转换结果

`g1_wr_md_v1` 缓存保存按片分隔的世界位置、WXYZ 骨盆姿态、29 维绝对关节角及索引，使用无 pickle 数组。原始 17 + 160 条，保留 17 + 151 条。按姿态和元数据排除 8 条重复合成静止段，按 Rev10 硬限和速度突跳排除 1 条。原始输入不改动。

有效 30,218 帧，30,050 个 RSI 参考状态，29,714 个片内四帧窗。训练在加载时重建速度、FK、`g1_fusion_4x58_v1` 特征和抽样权重。`v1/audit.json` 记录 seed 42 的 200,000 次抽样。内容指纹仅依赖来源、物理数组、版本、顺序及片段元数据，与机器路径无关。

```text
64e82a7f989bb051f5a75ddfedf40f28bafff98b3d8675aef6887152661cbb98
```
