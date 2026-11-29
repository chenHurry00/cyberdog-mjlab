# CyberDog2 25 cm 专家轨迹

独立于原 `../cyberdog2/` 的 17 段、3740 帧、50 Hz 数据。每段 trunk 原点离地高度的平均值为 **0.25 m**，保留原轨迹的上下起伏；不是每一帧锁死为 0.25 m。七段标准速度动作的整体高度范围为 0.24410～0.25251 m；全部动作（含高速）的整体范围为 0.22722～0.27262 m。

处理保留原 root XY、姿态、足端目标及接触时序，固定调整后的逐帧 root Z，重新解有界 IK，然后在 CyberDog2 模型上重算所有关节/刚体位姿与速度。`manifest.json` 保存输入/输出 SHA256、代码指纹及逐片段质量指标，`validation.json` 是独立读取导出文件进行的 FK、速度、关节限位、足底与支撑足滑检查；全部通过。输入是原数据 v2（提交 `c0665e2`）。

所有片段最大 IK 误差 9.72e-7 m，最小硬限位余量 0.226 rad，最大关节速度 13.37 rad/s，无非足部穿地。仅有运动学证据，尚未验证动力学跟踪、电机力矩或真机效果。首轮低高度 AMP 仍建议使用 stance/forward/backward/left/right/turn_left/turn_right 七段标准速度动作。

在仓库根目录复现：

```bash
python scripts/reheight_motion_cyberdog2.py
python scripts/check_motion_cyberdog2.py --motion-dir src/cyberdog_mjlab/assets/motions/cyberdog2_25cm
python scripts/play_motion_cyberdog2.py --motion-dir src/cyberdog_mjlab/assets/motions/cyberdog2_25cm --port 8083
```

尚未切换原 AMP 的默认数据路径；旧策略不会因新数据生成而改变高度。后续使用本数据训练时，应与 25 cm 姿态参考及高度目标保持一致。
