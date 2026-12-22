# G1 AMP MotionDecode 50 Hz 数据集

## 概览

**这是从原始 MotionDecode G1 CSV 选段、规范化并重采样得到的 LeRobot v3 运动数据集。**
本目录包含 160 条、每条 3 秒的 episode；采样率 50 Hz，每条 151 帧，共 24,160 帧。
数据用于 G1 的 AMP 示范运动，任务名为 `motion`，`meta/info.json` 中的划分为 `train: 0:160`。

## 数据来源与选段

原始数据来自 MotionDecode 的 120 Hz G1 29 DoF CSV。选段按片段的机体系平均
`vx`、`vy`、`wz` 挑选运动，并用速度桶覆盖正负方向和不同幅值。
**数据由原始 CSV 直接生成。**

| 选段类别 | Episode 数 | 说明 |
|---|---:|---|
| `vx_only` | 72 | 以前后速度为主的片段 |
| `vy_only` | 48 | 以侧向速度为主的片段 |
| `wz_only` | 32 | 以转向角速度为主的片段 |
| `standing` | 8 | 从同一原始站立姿态生成的静止片段 |
| 合计 | 160 | 152 条运动片段来自 152 个不同的 CSV |

每条非静止运动片段在原始 120 Hz CSV 中取 361 帧，区间为
`[start_frame, end_frame_exclusive)`，即包含起始帧、不包含结束帧。8 条 `standing`
从 `DB_Basic_Gait_00001.csv` 的第 0 帧生成：保留 root 高度、姿态和关节角，
将 root 的 XY 位置设为零，并将该姿态重复成 3 秒静止运动。

每条 episode 的 `motion.id` 保留了原始 CSV 相对路径及帧范围，格式为
`MotionDecode/samples/<原始路径>.csv#frames=<起始帧>:<结束帧>`；静止片段使用
`#frame=0&synthetic=standing&copy=<序号>` 标记原始帧和复制序号。选段类别与速度桶
没有作为独立字段写入本数据集；上表记录的是导出时的类别汇总。

## Episode 与原始 CSV 对应关系

**下表按本数据集的 `episode_index` 排列。** `原始 CSV` 为相对 MotionDecode 根目录的路径；
`原始帧` 使用 120 Hz CSV 的 `[起始帧, 结束帧)` 区间。每条输出 episode 均为 50 Hz、
`frame_index=0..150`。`速度桶/副本` 是选段标记，不属于 LeRobot 数据字段。

| Episode | 类别 | 原始 CSV | 原始帧 | 速度桶/副本 |
|---:|---|---|---|---|
| 0 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00930.csv` | `[600, 961)` | `vx_neg_00` |
| 1 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00212.csv` | `[1140, 1501)` | `vx_neg_00` |
| 2 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00487.csv` | `[1320, 1681)` | `vx_neg_00` |
| 3 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00169.csv` | `[540, 901)` | `vx_neg_00` |
| 4 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01003.csv` | `[480, 841)` | `vx_neg_01` |
| 5 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00211.csv` | `[1200, 1561)` | `vx_neg_01` |
| 6 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00486.csv` | `[1200, 1561)` | `vx_neg_01` |
| 7 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00979.csv` | `[660, 1021)` | `vx_neg_01` |
| 8 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00382.csv` | `[480, 841)` | `vx_neg_02` |
| 9 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00381.csv` | `[1320, 1681)` | `vx_neg_02` |
| 10 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_01064.csv` | `[1020, 1381)` | `vx_neg_02` |
| 11 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_01010.csv` | `[1440, 1801)` | `vx_neg_02` |
| 12 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00802.csv` | `[1020, 1381)` | `vx_neg_03` |
| 13 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00152.csv` | `[900, 1261)` | `vx_neg_03` |
| 14 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00151.csv` | `[2100, 2461)` | `vx_neg_03` |
| 15 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00892.csv` | `[1740, 2101)` | `vx_neg_03` |
| 16 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00132.csv` | `[660, 1021)` | `vx_neg_04` |
| 17 | `vx_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00099.csv` | `[1920, 2281)` | `vx_neg_04` |
| 18 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00686.csv` | `[1980, 2341)` | `vx_neg_04` |
| 19 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00125.csv` | `[3360, 3721)` | `vx_neg_04` |
| 20 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00326.csv` | `[2760, 3121)` | `vx_neg_05` |
| 21 | `vx_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00087.csv` | `[12540, 12901)` | `vx_neg_05` |
| 22 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00946.csv` | `[180, 541)` | `vx_neg_05` |
| 23 | `vx_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00082.csv` | `[11520, 11881)` | `vx_neg_05` |
| 24 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00401.csv` | `[1620, 1981)` | `vx_pos_06` |
| 25 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00336.csv` | `[1560, 1921)` | `vx_pos_06` |
| 26 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00038.csv` | `[5460, 5821)` | `vx_pos_06` |
| 27 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00202.csv` | `[5160, 5521)` | `vx_pos_06` |
| 28 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01905.csv` | `[1800, 2161)` | `vx_pos_06` |
| 29 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01904.csv` | `[480, 841)` | `vx_pos_06` |
| 30 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01909.csv` | `[540, 901)` | `vx_pos_07` |
| 31 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00214.csv` | `[540, 901)` | `vx_pos_07` |
| 32 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00297.csv` | `[2340, 2701)` | `vx_pos_07` |
| 33 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00300.csv` | `[1740, 2101)` | `vx_pos_07` |
| 34 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00290.csv` | `[1740, 2101)` | `vx_pos_07` |
| 35 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00293.csv` | `[1920, 2281)` | `vx_pos_07` |
| 36 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00284.csv` | `[1440, 1801)` | `vx_pos_08` |
| 37 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00272.csv` | `[1560, 1921)` | `vx_pos_08` |
| 38 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00097.csv` | `[1800, 2161)` | `vx_pos_08` |
| 39 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00268.csv` | `[660, 1021)` | `vx_pos_08` |
| 40 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00292.csv` | `[3240, 3601)` | `vx_pos_08` |
| 41 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00293.csv` | `[2520, 2881)` | `vx_pos_08` |
| 42 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00310.csv` | `[2340, 2701)` | `vx_pos_09` |
| 43 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00094.csv` | `[2880, 3241)` | `vx_pos_09` |
| 44 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00234.csv` | `[4080, 4441)` | `vx_pos_09` |
| 45 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00178.csv` | `[2760, 3121)` | `vx_pos_09` |
| 46 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00370.csv` | `[540, 901)` | `vx_pos_09` |
| 47 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00254.csv` | `[3660, 4021)` | `vx_pos_09` |
| 48 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00591.csv` | `[1080, 1441)` | `vx_pos_10` |
| 49 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00506.csv` | `[1080, 1441)` | `vx_pos_10` |
| 50 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `[1200, 1561)` | `vx_pos_10` |
| 51 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_01351.csv` | `[900, 1261)` | `vx_pos_10` |
| 52 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00048.csv` | `[3000, 3361)` | `vx_pos_10` |
| 53 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_00896.csv` | `[900, 1261)` | `vx_pos_10` |
| 54 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00177.csv` | `[300, 661)` | `vx_pos_11` |
| 55 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00127.csv` | `[840, 1201)` | `vx_pos_11` |
| 56 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_01243.csv` | `[540, 901)` | `vx_pos_11` |
| 57 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00104.csv` | `[4140, 4501)` | `vx_pos_11` |
| 58 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.2.Fast_Walking_Jogging/1.3.2.2.Jogging/BG_Jogging_00290.csv` | `[2040, 2401)` | `vx_pos_11` |
| 59 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00219.csv` | `[4020, 4381)` | `vx_pos_11` |
| 60 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00211.csv` | `[3240, 3601)` | `vx_pos_12` |
| 61 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00177.csv` | `[840, 1201)` | `vx_pos_12` |
| 62 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00674.csv` | `[300, 661)` | `vx_pos_12` |
| 63 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.2.Fast_Walking_Jogging/1.3.2.2.Jogging/BG_Jogging_00307.csv` | `[1620, 1981)` | `vx_pos_12` |
| 64 | `vx_only` | `samples/1.2.State_Transition_Category/1.2.2.Direction_Transition(Straight_Turn_Straight)/ST_Direction_Transition_01443.csv` | `[1260, 1621)` | `vx_pos_12` |
| 65 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00225.csv` | `[420, 781)` | `vx_pos_12` |
| 66 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00121.csv` | `[660, 1021)` | `vx_pos_13` |
| 67 | `vx_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00564.csv` | `[540, 901)` | `vx_pos_13` |
| 68 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.2.Fast_Walking_Jogging/1.3.2.2.Jogging/BG_Jogging_00262.csv` | `[1800, 2161)` | `vx_pos_13` |
| 69 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.2.Fast_Walking_Jogging/1.3.2.2.Jogging/BG_Jogging_00299.csv` | `[1740, 2101)` | `vx_pos_13` |
| 70 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.2.Fast_Walking_Jogging/1.3.2.2.Jogging/BG_Jogging_00320.csv` | `[1740, 2101)` | `vx_pos_13` |
| 71 | `vx_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00886.csv` | `[3060, 3421)` | `vx_pos_13` |
| 72 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01890.csv` | `[660, 1021)` | `vy_neg_00` |
| 73 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00221.csv` | `[2520, 2881)` | `vy_neg_00` |
| 74 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00496.csv` | `[1920, 2281)` | `vy_neg_00` |
| 75 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00314.csv` | `[360, 721)` | `vy_neg_00` |
| 76 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00360.csv` | `[120, 481)` | `vy_neg_01` |
| 77 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00494.csv` | `[420, 781)` | `vy_neg_01` |
| 78 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00322.csv` | `[120, 481)` | `vy_neg_01` |
| 79 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00219.csv` | `[1320, 1681)` | `vy_neg_01` |
| 80 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00312.csv` | `[1860, 2221)` | `vy_neg_02` |
| 81 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00217.csv` | `[780, 1141)` | `vy_neg_02` |
| 82 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00076.csv` | `[3120, 3481)` | `vy_neg_02` |
| 83 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01820.csv` | `[2400, 2761)` | `vy_neg_02` |
| 84 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00070.csv` | `[9840, 10201)` | `vy_neg_03` |
| 85 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00072.csv` | `[600, 961)` | `vy_neg_03` |
| 86 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00213.csv` | `[4860, 5221)` | `vy_neg_03` |
| 87 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00096.csv` | `[3000, 3361)` | `vy_neg_03` |
| 88 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00065.csv` | `[10080, 10441)` | `vy_neg_04` |
| 89 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00488.csv` | `[660, 1021)` | `vy_neg_04` |
| 90 | `vy_only` | `samples/1.4.Constrained_Gait_Category/1.4.6.Lateral_Walking/CGC_Lateral_Walking_00048.csv` | `[420, 781)` | `vy_neg_04` |
| 91 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00068.csv` | `[720, 1081)` | `vy_neg_04` |
| 92 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00093.csv` | `[4260, 4621)` | `vy_neg_05` |
| 93 | `vy_only` | `samples/1.4.Constrained_Gait_Category/1.4.6.Lateral_Walking/CGC_Lateral_Walking_00004.csv` | `[1200, 1561)` | `vy_neg_05` |
| 94 | `vy_only` | `samples/1.4.Constrained_Gait_Category/1.4.6.Lateral_Walking/CGC_Lateral_Walking_00005.csv` | `[540, 901)` | `vy_neg_05` |
| 95 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00081.csv` | `[420, 781)` | `vy_neg_05` |
| 96 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00071.csv` | `[18420, 18781)` | `vy_pos_06` |
| 97 | `vy_only` | `samples/1.4.Constrained_Gait_Category/1.4.6.Lateral_Walking/CGC_Lateral_Walking_00078.csv` | `[960, 1321)` | `vy_pos_06` |
| 98 | `vy_only` | `samples/1.4.Constrained_Gait_Category/1.4.6.Lateral_Walking/CGC_Lateral_Walking_00128.csv` | `[1020, 1381)` | `vy_pos_06` |
| 99 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00040.csv` | `[6660, 7021)` | `vy_pos_06` |
| 100 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00056.csv` | `[15720, 16081)` | `vy_pos_07` |
| 101 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00064.csv` | `[6420, 6781)` | `vy_pos_07` |
| 102 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00489.csv` | `[3060, 3421)` | `vy_pos_07` |
| 103 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00214.csv` | `[2280, 2641)` | `vy_pos_07` |
| 104 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00133.csv` | `[6360, 6721)` | `vy_pos_08` |
| 105 | `vy_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.5.Slow_Lateral_Movement/SPA_Slow_Lateral_Movement_00118.csv` | `[4140, 4501)` | `vy_pos_08` |
| 106 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00216.csv` | `[1140, 1501)` | `vy_pos_08` |
| 107 | `vy_only` | `samples/1.4.Constrained_Gait_Category/1.4.6.Lateral_Walking/CGC_Lateral_Walking_00114.csv` | `[720, 1081)` | `vy_pos_08` |
| 108 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00265.csv` | `[2040, 2401)` | `vy_pos_09` |
| 109 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01832.csv` | `[1080, 1441)` | `vy_pos_09` |
| 110 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00218.csv` | `[600, 961)` | `vy_pos_09` |
| 111 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00495.csv` | `[60, 421)` | `vy_pos_09` |
| 112 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01877.csv` | `[2640, 3001)` | `vy_pos_10` |
| 113 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01896.csv` | `[6120, 6481)` | `vy_pos_10` |
| 114 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00220.csv` | `[540, 901)` | `vy_pos_10` |
| 115 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00497.csv` | `[120, 481)` | `vy_pos_10` |
| 116 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00222.csv` | `[1260, 1621)` | `vy_pos_11` |
| 117 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01819.csv` | `[1320, 1681)` | `vy_pos_11` |
| 118 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.4.Running/DB_Running_00076.csv` | `[120, 481)` | `vy_pos_11` |
| 119 | `vy_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00331.csv` | `[180, 541)` | `vy_pos_11` |
| 120 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.4.Running/DB_Running_00529.csv` | `[4020, 4381)` | `wz_neg_00` |
| 121 | `wz_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00065.csv` | `[4620, 4981)` | `wz_neg_00` |
| 122 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00082.csv` | `[1680, 2041)` | `wz_neg_00` |
| 123 | `wz_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00070.csv` | `[4260, 4621)` | `wz_neg_00` |
| 124 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00057.csv` | `[3540, 3901)` | `wz_neg_01` |
| 125 | `wz_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00084.csv` | `[4260, 4621)` | `wz_neg_01` |
| 126 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00060.csv` | `[3600, 3961)` | `wz_neg_01` |
| 127 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00477.csv` | `[60, 421)` | `wz_neg_01` |
| 128 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00854.csv` | `[6840, 7201)` | `wz_neg_02` |
| 129 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00085.csv` | `[420, 781)` | `wz_neg_02` |
| 130 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.3.Medium_Speed_Running_Sprinting/1.3.3.1.Moderate_speed_running/BG_Moderate_speed_running_00716.csv` | `[1020, 1381)` | `wz_neg_02` |
| 131 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00077.csv` | `[300, 661)` | `wz_neg_02` |
| 132 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00088.csv` | `[420, 781)` | `wz_neg_03` |
| 133 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00053.csv` | `[360, 721)` | `wz_neg_03` |
| 134 | `wz_only` | `samples/1.11.Special_Population_Actions/1.11.4.Special_Gait_and_Movement/1.11.4.4.Small_Backward_Steps/SPA_Small_Backward_Steps_00032.csv` | `[720, 1081)` | `wz_neg_03` |
| 135 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00263.csv` | `[6300, 6661)` | `wz_neg_03` |
| 136 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00002.csv` | `[420, 781)` | `wz_pos_04` |
| 137 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_01866.csv` | `[3360, 3721)` | `wz_pos_04` |
| 138 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00004.csv` | `[600, 961)` | `wz_pos_04` |
| 139 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.1.Normal_Walking/BG_Normal_Walking_00856.csv` | `[6720, 7081)` | `wz_pos_04` |
| 140 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00123.csv` | `[120, 481)` | `wz_pos_05` |
| 141 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00100.csv` | `[360, 721)` | `wz_pos_05` |
| 142 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00478.csv` | `[60, 421)` | `wz_pos_05` |
| 143 | `wz_only` | `samples/1.3.Basic_Gait_Category/1.3.3.Medium_Speed_Running_Sprinting/1.3.3.1.Moderate_speed_running/BG_Moderate_speed_running_00714.csv` | `[1020, 1381)` | `wz_pos_05` |
| 144 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00036.csv` | `[720, 1081)` | `wz_pos_06` |
| 145 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00083.csv` | `[120, 481)` | `wz_pos_06` |
| 146 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00108.csv` | `[420, 781)` | `wz_pos_06` |
| 147 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00106.csv` | `[1380, 1741)` | `wz_pos_06` |
| 148 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00124.csv` | `[420, 781)` | `wz_pos_07` |
| 149 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00224.csv` | `[660, 1021)` | `wz_pos_07` |
| 150 | `wz_only` | `samples/1.4.Constrained_Gait_Category/1.4.8.Turning_in_Place/CGC_Turning_in_Place_00115.csv` | `[480, 841)` | `wz_pos_07` |
| 151 | `wz_only` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.2.Direction_Changing_Gait/DB_Direction_Changing_Gait_00226.csv` | `[600, 961)` | `wz_pos_07` |
| 152 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=01` |
| 153 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=02` |
| 154 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=03` |
| 155 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=04` |
| 156 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=05` |
| 157 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=06` |
| 158 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=07` |
| 159 | `standing` | `samples/1.7.Daily_Life_Behaviors/1.7.3.Locomotion_and_Posture_Change/1.7.3.1.Basic_Gait/DB_Basic_Gait_00001.csv` | `0（静止姿态）` | `copy=08` |

## 处理方式

1. 检查所选 CSV 的表头、帧数和文件哈希，按上述帧区间取出运动，或生成静止片段。
2. 将源数据的 WXYZ 四元数转为连续、单位长度的 XYZW 四元数，并将 29 个关节重排为
   G1 规范顺序；在 120 Hz 下根据裁剪后的姿态和关节角重新计算 root 和关节速度。
3. 将规范化的 120 Hz 片段转换为 50 Hz：root 位置和关节角做线性插值，root 姿态做
   四元数球面插值；随后在 50 Hz 时间网格上重新计算 root 线速度、root 角速度和关节速度。
   每条运动因此变为 151 帧。
4. 将运动写入 LeRobot v3 的 Parquet 文件，并生成 episode 元信息。

## 数据字段

运动字段为 `motion.id`、`motion.root_link_position_w`、
`motion.root_link_quaternion_w`、`motion.root_link_linear_velocity_w`、
`motion.root_link_angular_velocity_w`、`motion.joint_position` 和 `motion.joint_velocity`。
另有 LeRobot 标准的时间戳、帧序号、episode 序号等索引字段。姿态四元数为 XYZW，
root 线速度和角速度均在**世界坐标系**下存储；如需分析机体系 `vx`、`vy`、`wz`，
应先用对应帧的 root 姿态将速度旋转回机体系。
