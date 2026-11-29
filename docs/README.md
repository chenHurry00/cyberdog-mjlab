# 文档导航

从 [项目首页](../README.md) 完成安装与快速检查后，可按下面的路线了解训练与部署。

| 路线 | 内容 | 入口 |
|---|---|---|
| 仿真与训练 | Flat / Rough PPO、AMP、专家数据与评估 | [训练总览](cyberdog2-blind-locomotion/README.md) |
| Rough 地形 | 地形课程、专用评估与已训练候选 | [地形训练](cyberdog2-blind-locomotion/rough-terrain.md) |
| 动力学与随机化 | 固件 PD、误差保护、动作延迟与 sim-to-real 取舍 | [设计与验证](cyberdog2-blind-locomotion/sim2real-randomization.md) |
| 模型部署 | ONNX、TensorRT、LCM 和终端控制 | [部署总览](cyberdog2-nx-deploy/README.md) |
| 设备准备 | Jetson 软件栈、系统恢复与 SSH 配置模板 | [系统配置](cyberdog2-nx-deploy/system-provisioning.md) |

## 阅读实验记录

- 文档中的历史指标对应当时的检查点、配置和评估协议，不代表当前默认配置的重新评估。
- `artifacts/`、`logs/`、检查点、engine 和临时控制脚本属于开发归档，未随仓库分发；文档保留其路径作为实验来源说明。
- `$PROJECT_ROOT` 表示自己的项目目录，`$REFERENCE_ROOT` 表示可选的参考项目父目录；它们不是仓库内置环境变量。示例中的 `<...>` 需要替换为自己的配置。
- 公开仓库不记录具体设备地址、账号、序列号或当前运行会话。实机运行状态以现场检查为准。
