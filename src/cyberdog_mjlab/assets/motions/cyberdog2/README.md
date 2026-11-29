# CyberDog2 平地运动学专家数据 v2

17 段、3740 帧、50 Hz。来源是 Go2 MJLab 平地策略动作，经过目标足轨迹构造、支撑落足点锁定与 CyberDog2 限位 IK；不是原始动物 mocap，也不是 CyberDog2 策略实测。源/目标模型、重定向代码及各源/输出文件 SHA256 见 `manifest.json`。

必需字段为 `fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`；另保存显式 `body_names`、`joint_names`、四足 `contact`、实际与目标足端位置。四元数 wxyz；刚体位置为 link 原点，线速度和角速度为世界系，关节单位 rad/rad/s。关节顺序 FL/FR/RL/RR，每腿 hip/thigh/calf；13 刚体为 trunk 加每腿 hip/thigh/calf，顺序写在每个 NPZ 中。

`contact` 是按源足高估计的支撑标签，不是接触力测量。支撑足滑通过修改轨迹抑制，接近零的足滑是运动学构造结果，不能据此断言动力学可跟踪。尚未验证逆动力学力矩、摩擦锥或真实电机能力。

首轮训练选择 stance、forward、backward、left、right、turn_left、turn_right 七段。forward_fast、forward_faster、left_fast、right_fast 的最小硬限位余量仅 0.01 rad，保留供后续检查，首轮不采样。其余更快动作也暂不加入首轮。片段终点不保证与起点连续，AMP 只能在同一片段的有效时间内采样相邻状态，不得跨片段或循环边界配对。

运行 `python scripts/check_motion_cyberdog2.py` 核验数据；`python scripts/play_motion_cyberdog2.py` 启动浏览器回放。该数据不保证与其他 CyberDog2 质量、关节几何或骨架版本兼容。

v2 修正了端点速度约定：根位姿与关节速度用二阶差分，全部 link 原点速度用 MuJoCo 雅可比传播。初版对关节和刚体角速度分别差分，首尾阶数不同；将数据写入真实环境时发现最高约 2 rad/s 的端点角速度不一致。当前真实 L20 场景中 195 维专家/在线特征最大误差约 `1.91e-6`，包括端点。位姿轨迹和接触标签不变。

数据来源目录：开发时的 `go2_mjlab/src/assets/motions/go2/`。全部文件 SHA256 与目标 FK/速度一致性独立检查通过；完整结果见 `validation.json`。身体位置直接差分与瞬时运动学速度存在正常离散误差，不能再把二者当作必须逐元素相等的两种速度定义。
