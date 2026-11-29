# 部署链路与 TUI

## 结论

底层 `cyberdog_motor_sdk` 通过 LCM 暴露关节级控制，RL 策略可以绕过高层运动指令直接下发 `MotorCmd`。已完成离线链路验证并进行真机阻尼、站立和运控测试。当前部署为 Flat25 model_4000，真机与仿真的运动差异仍待解决，当前配置及验证见 [flat25-deployment.md](./flat25-deployment.md)。

## 通信与接口

| 项 | 值 |
|---|---|
| 传输 | LCM UDP 组播 `udpm://239.255.76.67:7667?ttl=255` |
| 状态估计 | `udpm://239.255.76.67:7669?ttl=255` |
| 指令通道 | `motor_ctrl`（`motor_ctrl_lcmt`） |
| 状态通道 | `spi_data`、`motor_ctrl_state`、`state_estimator` |
| 控制频率 | 策略 50 Hz；SDK 示例 500 Hz |
| NX 地址 | `<nx-host>`，运控板 `<control-board-host>`，RTT 0.32 ms |

`MotorCmd` 字段：`q_des/qd_des/kp_des/kd_des/tau_des`，各 12 维。

## 关节顺序与符号

两套顺序不同，所有跨边界数据必须映射：

| 来源 | 顺序 |
|---|---|
| 训练 / ONNX | FL, FR, RL, RR |
| SDK / motor_ctrl | FR, FL, RR, RL |

```python
TRAIN_TO_SDK = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
```

SDK 的 `custom_interface.cpp` 对 q/qd/tau 统一乘符号 `(1,-1,-1)×4`；Python 侧 `bridge.py` 复刻了该逻辑：订阅 `spi_data` 后乘 `MOTOR_SIGNS` 转用户坐标，发送前再乘一次。

## 模式切换与安全

1. 连续发送全零 `MotorCmd` 约 1 s，激活电机控制模式并复位通信超时
2. 运控板通信超时 500 ms → 接管并趴下；位置目标相对实测关节角的误差钳位为髋 8°/10°、膝 12°，不是简单的相邻目标变化限制，见 [flat-motion-diagnosis.md](./flat-motion-diagnosis.md#运控板附加处理)
3. 退出：重启机器人，或发送全零帧后停止
4. APP 需断开，避免指令冲突
5. 官方安全保护（过流、低电、电机错误、通信中断）始终运行；姿态/跌倒保护需自己实现

部署代码的安全层：

- `err_flag` 的 BIT1 通信超时或 `motor_flags` 低 30 位电机错误触发阻尼；BIT0 间隔警告、BIT2–4 误差钳位警告不直接停止策略
- 状态超过 200 ms 未更新视为失联
- 正常退出（Esc / z）及控制循环异常均执行收尾，尝试发送三帧阻尼指令、停止状态订阅并在控制线程释放 CUDA context
- 速度指令限幅在训练分布内：vx ±0.6、vy ±0.3、wz ±0.5

## 代码结构

```
deploy/
├── lcm/cyberdog_msgs.lcm        # 与 C++ 头文件对应的消息定义
└── cyberdog_deploy/
    ├── config.py                # 关节映射、符号、限幅、观测布局
    ├── lcm_types/               # lcm-gen 生成的 Python 类型
    ├── bridge.py                # LCM 收发 + 状态快照
    ├── obs_builder.py           # 47 维观测（含 projected_gravity、phase）
    ├── policy.py                # TensorRT 推理
    ├── runner.py                # 50 Hz 主循环 + 安全状态机
    └── tui.py                   # curses 键盘界面
scripts/
├── run_deploy.py                # 入口（TUI + 控制线程）
└── selfcheck_deploy.py          # 离线自检（不连 LCM）
```

TUI 键位：小写 `w/s` 前后、`a/d` 横移、`q/e` 转向；`空格` 软启动站立，约 2 s 后 `P` 进入运控；数字 `0` 清零 vx/vy/wz 并保持当前模式，`X` 清零并切回阻尼；小写 `r` 重置策略状态；`[ ]` 调 KP，`, .` 调 KD；`Esc` 或小写 `z` 退出。

## 验证结果（2026-11-25，目标 NX）

| 项 | 结果 |
|---|---|
| LCM fingerprint | 5 个消息与 C++ `getHash()` 完全一致 |
| ONNX opset | 18 → 11 重导出，数值差 **0.0** |
| TRT FP16 | **构建失败**：TRT 8.0.1 对 `Gemm+Elu` 无可用实现 |
| TRT FP32 | 构建成功；输出与 ONNX 一致（q_des 逐项吻合） |
| FP32 延迟 | GPU mean 0.112 ms / P99 0.173 ms；E2E mean 0.137 ms / P99 0.233 ms |
| 离线自检 | 默认姿态 + 零指令 → obs 47 维（仅 gravity z=-1）→ action 12 维 |

### 已修复的问题

- `lcm_types` 导入方式错误：`from .lcm_types import motor_ctrl_lcmt` 导入的是模块，需 `from .lcm_types.motor_ctrl_lcmt import motor_ctrl_lcmt`
- dummy 状态把训练顺序的默认姿态直接赋给 SDK 顺序的 `q`，导致 `joint_pos_rel` 出现 ±0.2 错位；已引入 `SDK_DEFAULT_JOINT_POS`
- 训练侧 ONNX 的归一化分母是 `std + 0.01`，不是 `std`；重导出时直接使用 ONNX 常量保证一致

## 尚未验证

1. **关节零位和执行器模型**：关节映射已核验，但没有完整实机参数辨识和模型拟合
2. **跟随能力**：旧 Flat 的 20/0.5 动态记录已发现左后膝失跟随与板载误差钳位；新 Flat25 的受控跟随对照待完成
3. **端到端延迟**：已观测约 50 Hz 指令和周期抖动，但未测出传感器→策略→电机的完整时延分布
4. **显示缺陷**：当前腿名标签错误套用训练顺序，实际数组为 SDK 顺序；控制间隔字段本为 ms，界面重复乘 1000。分析必须使用原始数组、SDK 关节顺序和实际时间戳

## 运行方式

```bash
# 离线自检（安全）
python3 /SDCARD/deploy/selfcheck_deploy.py /SDCARD/deploy/policy2500_fp32.engine

# 真机（会进入电机模式，务必先悬空）
cd /SDCARD/deploy && python3 run_deploy.py --engine policy2500_fp32.engine

# 只推理不发指令
python3 run_deploy.py --engine policy2500_fp32.engine --dry-run
```
