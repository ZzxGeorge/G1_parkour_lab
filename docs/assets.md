# 资产与上游来源

## 随仓库提供

- [G1 29DoF Rev10 资产](../source/instinctlab/instinctlab/assets/resources/unitree_g1/official_rev10)包含物理机器人、Play 使用的无碰撞参考机器人和网格。原始描述来自 [Unitree ROS](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/g1_description)。
- [动作数据和选择文件](../source/instinctlab/instinctlab/tasks/shadowing/beyondmimic/config/g1/motions)供训练与回放使用。Climb58 主线选用 `climb_58_clip_02_retargeted.npz`。Vault、LowStep 和 LowClimb76 的配置在模块加载时也会读取动作元数据。
- [动作转换说明](../source/instinctlab/instinctlab/tasks/shadowing/beyondmimic/config/g1/motions/parkour/README.md)列出从 [PHP Parkour](https://github.com/amazon-far/php_parkour) 选取的数据和本项目的转换方式。保留上游的 [LICENSE](licenses/php_parkour-LICENSE) 和 [NOTICE](licenses/php_parkour-NOTICE)。

本项目基于 [InstinctLab](https://github.com/ChaoMingSanHua/InstinctLab) 和 [instinct_rl](https://github.com/ChaoMingSanHua/instinct_rl) 的代码，增加了 G1 多教师蒸馏、高程与深度两阶段统一 PPO、深度观测及相关训练工具。两份源码保留各自的 [InstinctLab LICENSE](../source/instinctlab/LICENSE)、[instinct_rl LICENSE](../source/instinct_rl/LICENSE) 和文件头声明。上游包的构建元数据与随附许可文本有差异，各组件的原始声明分别保留。

## 可选的完整 PHP 数据

五阶段训练直接使用上面的项目内资产。完整 `php_parkour/` 是单独的本地仓库，父项目忽略它，避免将嵌套 Git 目录或原始大压缩包提交到源码仓库。已有本地数据时无需重复下载。

新机器如需扩展动作，在项目根目录的 Bash 中执行以下命令。固定的上游版本包含[发布清单及 SHA-256](https://github.com/amazon-far/php_parkour/blob/c7c9ce3fc75a8754a7e403c58de3b6933254d01b/release-assets.json)。上游下载器按清单校验并解压各组数据。下载后的动作、地形、匹配库和参考学生模型按与本地对应的目录命名。

```bash
git clone https://github.com/amazon-far/php_parkour.git php_parkour
git -C php_parkour checkout --detach c7c9ce3fc75a8754a7e403c58de3b6933254d01b

for name in databases motions-high-climb-76 motions-high-step motions-locomotion motions-low-climb-76 motions-low-step student; do
  folder="php_parkour/php-${name}-v1"
  if [[ "$name" == databases ]]; then
    folder="php_parkour/php-motion-matching-database-v1"
  fi
  python php_parkour/scripts/download_assets.py "$name" --destination "$folder" || break
  python php_parkour/scripts/download_assets.py "$name" --destination "$folder" --verify || break
done
```

地形文件位于 `php_parkour/php-motion-matching-database-v1/terrain/`。需要原始压缩包时可从发布清单中的 `archive.url` 另行获取。训练时生成的 `logs/`、导出权重以及设备标定文件也由各机器单独保存。
