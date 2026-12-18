# G1 29DoF EDU 深度相机核对与训练配置

核对日期：2026-11-26。适用深度 DAgger、Masked Transition Depth PPO 及两者 Play。

深度 DAgger 的教师和学生历史独立配置：`Instinct-Unified-Depth-Dagger-G1-v0`
使用 Hist5 高程教师（3115 维），学生使用单帧本体（96 维）及四帧深度（6144 维），合计 6240 维。
带 `-Hist5` 的任务使用同一 Hist5 教师，学生本体改为五帧，合计 6624 维。
教师 checkpoint 通过 `--teacher_checkpoint` 指定；这是加载冻结教师，不是恢复学生训练。

## 官方资料与参数边界

宇树 [G1 手册](https://marketing.unitree.com/article/en/G1/User_Manual.html) 标注 D435i。
[官方 29DoF Rev1.0 URDF](https://github.com/unitreerobotics/unitree_ros/blob/master/robots/g1_description/g1_29dof_rev_1_0.urdf)
提供 torso_link → d435_link 的名义安装变换。该变换不是逐台测量的光学外参。

| 项目 | 核对结果 |
|---|---|
| 型号、模组 | RealSense D435i、D430 双目深度模组 |
| 双目基线 | 50 mm |
| 深度视场 | HD 标称水平 87°、垂直 58°；VGA 标称 75°、62°，不能混用 |
| 深度输出 | Z16；通过设备 depth_scale 换算为米制光轴 Z，不是射线长度 |
| USB 3 深度 profiles | 1280×720：6/15/30 Hz；848×480、640×480、640×360、480×270、424×240：6/15/30/60/90 Hz |
| 安装平移 | torso 坐标系 (0.0576235, 0.01753, 0.42987) m |
| 安装旋转 | URDF rpy=(0, 0.8307767239493009, 0)，约下俯 47.6° |
| 光学坐标系 | ROS optical：右 x、下 y、前 z；代码进行了坐标转换 |
| RGB / IMU | D435i 同时有 RGB 与 IMU；当前 actor 不使用其数据 |

基线、视场、流规格来源：[RealSense D400 数据手册，2026-03，表 3-49、4-2](https://www.realsenseai.com/wp-content/uploads/2026/03/RealSense-D400-Series-Datasheet-Mar-2026.pdf)。
像素坐标、标定内参与深度单位来源：[SDK 投影说明](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)。
完整电气、机械、温度、RGB 和 IMU 规格以数据手册为准，不作为深度 actor 的配置参数。

848×480@30 Hz 是本项目选定的受支持 profile，**不代表宇树出厂启用该 profile**。
相机的序列号、固件、fx/fy/ppx/ppy、畸变、depth_scale、曝光、增益、激光功率、实际帧间隔及链路延迟需从设备读取。
0.3–3 m 是策略沿用的输入裁剪区间，不是硬件的绝对测量边界。

## 修正内容

旧实现直接渲染 48×32，并同时设置两个 aperture。
[Isaac Lab 2.3.2 Camera 源码](https://github.com/isaac-sim/IsaacLab/blob/v2.3.2/source/isaaclab/isaaclab/sensors/camera/camera.py)
的 `_update_intrinsic_matrices()` 明确说明渲染不使用 vertical aperture / aperture offsets，且令 fy=fx。
因此旧配置实际垂直视场约 64.6°，不能靠修改 vertical_aperture 修好。

现在使用覆盖目标视野的方形像素 RTX 渲染相机，再依据目标内参选取射线，输出仍为 48×32。
默认目标内参从 HD 标称 87°×58°推算，**不是测得的设备标定值**。
支持 fx≠fy、非中心主点；只接受无畸变的 rectified depth，非零畸变会报错而不默默忽略。
不做 RGB 对齐。采用 nearest-exact 的原始流像素选择规则，避免深度边缘和空洞被插值成虚假深度。

默认渲染代理已恢复为 48×32，不是 D435i 硬件分辨率，也不是完整渲染 848×480 后缩小。
射线重采样仍有最多半个代理像素的最近邻量化误差。可提高 `render_width/render_height`，例如 424/288，检查几何收敛；显存与渲染耗时会增加。

相机按 30 Hz 绝对时间调度。物理步长为 5 ms、控制为 50 Hz；只有相机采样到期才触发渲染，随后立即提取和处理该采样帧。
采样落在截止时刻后的第一个物理步，时间误差小于 5 ms，不会随回合长度累积。没有 reset 时每秒 30 次渲染；reset 仍需额外渲染一次，频繁 reset 时总渲染次数会增加。
该路径由 `envs/scheduled_camera_step.py` 实现，保持 Isaac Lab 2.3 的 action、manager、recorder、reset 顺序，其他任务仍使用原有 step。
所有并行环境共享采集相位，避免逐环境相位导致几乎每个物理步都需要整批渲染。训练启动时随机化一次公共相位，Play 相位固定为零。
控制每 20 ms 读取最新已到达的深度帧。部署也应采用原生 30 Hz 相机流和 50 Hz 最新帧读取，不再额外降采样到 25 Hz。
四帧历史仍按控制步取样，跨度 60 ms，会包含重复相机帧。重复帧保留相同噪声与丢点。
逐环境 reset 不改变公共采样时钟；清除该环境的待到达队列，用 reset 后的图像立即初始化缓存与历史，不让上一回合图像混入。这个首次图像初始化是仿真 reset 的特例，不经过延迟。

没有实机数据时，启用以下**训练假设**，不是厂商参数或设备标定：

| 参数（D435iDepthCfg） | 默认值 | 含义 |
|---|---|---|
| `delay_range_s` | `(0.0, 0.04)` | 每环境、每次 reset 采样基础交付延迟 |
| `delay_jitter_s` | `0.005` | 每帧均匀 ±5 ms 抖动，最终延迟不小于零 |
| `frame_drop_prob` | `0.01` | 每帧 1% 概率不交付，保留此前收到的图像 |
| `play_delay_s` | `0.02` | Play 固定假设延迟 20 ms，不启用随机抖动或整帧丢失 |

这与原有 1% 像素丢点是两项不同随机化。延迟队列按采集时间选择最新已到达帧，不允许迟到的旧帧覆盖新帧。
可用训练参数 `env.depth_camera.delay_range_s=[0.0,0.0] env.depth_camera.delay_jitter_s=0.0 env.depth_camera.frame_drop_prob=0.0` 关闭时序随机化；Play 零延迟测试将 `play_delay_s` 设为零。
日志 `Depth/frame_age_ms` 和 `Depth/frame_age_max_ms` 是当前控制观测所用图像距采集时刻的平均/最大年龄，包含等待下一控制步和丢帧造成的额外陈旧时间，不等于单纯交付延迟。
默认队列容量为四帧，4096 环境仅队列图像约 96 MiB（不含其他缓存）；它不会保存原始 848×480 图像。

## 最后一阶段 Depth PPO 的深度图随机化

普通版和 Hist5 训练默认开启。配置入口为
[`DepthPpoRandomizationCfg`](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_depth_ppo_cfg.py)。
训练启动时可查看 `[Depth PPO DR]`。Depth DAgger 继续使用原有的 0.01 m 高斯噪声和 1% 独立丢点。
标准 Play 任务通过 `observations.policy.enable_corruption=False` 关闭图像扰动，仍有固定 20 ms 交付延迟。

参考 [Hiking in the Wild 附录 A.4.2](https://arxiv.org/pdf/2601.07718#page=15) 的仿真侧处理步骤。
[公开 parkour 配置](https://github.com/project-instinct/InstinctLab/blob/main/source/instinctlab/instinctlab/tasks/parkour/config/parkour_env_cfg.py#L382-L390)
默认启用裁剪、3×3 高斯模糊（σ=1）和归一化。这里保留已有策略的全视野投影、0.3～3 m、48×32、30 Hz 采集和四帧历史。
下列概率、深度噪声曲线和空洞尺寸是本任务的实验初值，未用实机标定。

| 参数（除特别标明外均在 `env.depth_dr` 下） | 默认值 | 作用 |
|---|---:|---|
| `enabled` | `true` | 关闭后回到增强前的深度预处理 |
| `env.depth_noise_std_m` 和 `far_noise_std_m` | 0.01、0.03 m | 按有效光轴深度线性插值高斯标准差 |
| `env.depth_dropout_prob` | 0.01 | 独立像素丢点 |
| `edge_threshold_m` 和 `edge_dropout_prob` | 0.25 m、0.30 | 比左右两像素范围内最近表面远超过阈值时，按每列连续三行共享的抽样生成背景侧空洞 |
| `patch_dropout_prob` | 0.005 | 每个 2×3 像素块单独抽样，模拟低纹理区域缺测 |
| `blur_prob` 和 `blur_sigma_px` | 0.50、1.0 px | 每环境每次采集独立决定是否做 3×3 高斯模糊，忽略无效邻居并重新归一化权重 |
| `ood_frame_prob` | 0.002 | 每次采集按环境独立抽样，用均值 0.5、标准差 0.25 的高斯图替换该帧，裁剪到 [0,1] |

视差空洞是图像空间近似。普通帧中原始无效像素与新增空洞均映射为 1。整帧异常会产生一张新噪声图，与交付丢帧时继续读取旧图不同。
每张新图只处理一次，再进入原有延迟队列。重复读取沿用同一份扰动，局部 reset 只重采对应环境。PPO actor 和动作保持参考共享同一份原始观测。
部署端沿用确定性预处理，不注入训练扰动。

基线对照可在原训练命令末尾加 `env.depth_dr.enabled=false`。单独关闭整帧异常可加
`env.depth_dr.ood_frame_prob=0.0`。这些参数属于环境配置，从旧 PPO 续训时也按本次训练配置生效。
建议固定初始化模型、环境数和 seed，对比成功率、分段关节与根节点误差、`Depth/far_pixel_fraction` 和 `Perf/total_fps`。

## 配置和实机读取

统一入口：`source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/d435i_camera.py` 的 `D435iDepthCfg`。
采集周期在 DAgger / Depth PPO 环境的 `depth_update_period_s`，当前为 `1/30` 秒，不要求与控制周期整除。
投影和预处理位于同目录 `depth_distillation_utils.py`；安装及观测接入在 `unified_depth_dagger_cfg.py`。

在连接相机、安装 pyrealsense2 的机器人上执行（该脚本需占用深度流）：

```bash
python scripts/tools/read_d435i_calibration.py --output d435i_calibration.json
```

多相机时加 `--serial SERIAL`。脚本启动指定的 848×480@30 Hz Z16 流，保存设备、内参、畸变、深度单位、当前选项、支持的深度传感器 profiles 和 31 帧时间戳；它不代表读取了其他进程此前启用的 profile。
复制 JSON 到训练服务器后，在原训练命令追加：

```bash
env.depth_camera.calibration_file=/absolute/path/d435i_calibration.json
```

无 JSON 时可以直接编辑 D435iDepthCfg 中四个内参；需同时填写。
运行时会重新应用配置，确保 Hydra 覆盖在创建 scene 前生效。Play 采用相同环境配置/保存配置，不使用未经支持的 Play 命令行覆盖形式。
实机采集应使用同一 profile，先乘 depth_scale，再按 nearest-exact 缩小到 48×32，使用同一裁剪/归一化及 50 Hz 控制历史。

## 尚不能仅靠官方资料保证的部分

本次没有把 RTX 几何深度冒充完整的 D435i 双目成像仿真。主动红外、纹理依赖的匹配失败、遮挡空洞、曝光与 USB 延迟仍需实测建模。
原有 0.01 m 高斯噪声、1% 丢点只是训练随机化，不是厂商精度规格；本次没有编造新的官方噪声参数。
URDF 的 d435_link 到实际 depth optical origin 的逐台误差也需要外参标定，不能擅自增加手册中的外壳尺寸补偿。

旧 checkpoint 的输入形状虽然不变，视野和时序分布已改变；建议重新进行深度 DAgger，再做 Depth PPO。
现有 MuJoCo/C++ 部署与已导出旧策略未自动改写。MuJoCo 的旧 25 Hz 发布周期需要同步为 30 Hz，投影及重采样也需同步；实机使用自然产生的延迟，不应再次叠加训练中的模拟延迟。

CPU 测试覆盖目标视场、非中心主点、不同 fx/fy、射线覆盖、米制 Z 保持、非法标定、30 Hz 长期频率、按需渲染顺序、局部 reset、重复帧跳过重采样、延迟交付与丢帧。
当前 Windows 未运行 Isaac Sim RTX 或连接 D435i，需在训练服务器上小规模运行，确认渲染、frame 计数和吞吐量后扩大并行环境数。
