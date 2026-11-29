# CyberDog2 NX 部署

[项目首页](../../README.md) · [文档导航](../README.md)

## 部署路径

训练机导出 ONNX，在 Jetson Xavier NX 上构建 TensorRT engine，通过 Python 运行时和 LCM 连接底层电机接口。NX 端使用系统 TensorRT、PyCUDA 与 LCM，不需要安装训练环境或 PyTorch。

```text
保存的检查点 + params/
          ↓
       ONNX
          ↓  在目标 Jetson 上构建
  TensorRT FP32 engine
          ↓
  47 维观测 → 12 维动作 → LCM motor_ctrl
```

当前部署配置对齐 **Rough 1 ms、第 2000 轮**，使用 47→12 接口、20 ms 策略周期、KP=30、KD=0.5。部署时不使用 critic 的地形扫描。engine、观测归一化、站姿、动作偏置和配置来自同一检查点。

## Rough 1 ms 候选

目标检查点 SHA256 为 `f132672453884a4331e3849246ad832138776b67a81f4b2088b6995b44265970`。提交记录中的训练侧 ONNX 最大误差为 `1.19e-7`；部署配置一致性与非有限策略输出回退到阻尼均有回归覆盖。该候选尚未在 NX 构建 engine 或上机，执行流程见 [Rough 1 ms 部署](rough1ms-deployment.md)。

## 已验证内容

| 内容 | 历史证据 | 边界 |
|---|---|---|
| 目标软件栈 | Ubuntu 18.04、JetPack 4.6 / CUDA 10.2、TensorRT 8.0.1、Python 3.6.9 | 描述参考设备，其他版本需独立验证 |
| Flat E5 第 3000 轮数值 | 128 输入，NX FP32 对原 actor 最大误差 `8.34e-7` | 单检查点数值一致性 |
| NX Python 推理 | median `0.644 ms`，P99 `0.866 ms` | 不代表完整控制链路时延 |
| 启动与控制 | 约 50 Hz；等待固件握手确认后进入零速阻尼 | 未验证多次冷启动可靠性 |
| 部署回归 | 本地/NX 各 17 项历史测试通过 | 量化真机行走仍需独立采样 |

## 重要接口经验

- 训练关节顺序为 FL/FR/RL/RR，SDK 为 FR/FL/RR/RL，必须在边界映射。
- 状态估计四元数为 wxyz，观测构造使用 xyzw；接收端负责转换。错误约定曾导致重力方向错误并破坏行走。
- 固件对位置误差、力矩和通信时序存在保护，理想 PD 仿真通过不足以说明真实关节能够跟随。
- CUDA context 由控制线程显式持有并释放；策略对象也在该线程中创建。
- 启动保持全零握手直到状态确认就绪，最多等待 6 s；不自动站立或进入运控。

## 运行入口

先阅读 [系统恢复](system-provisioning.md) 和 [接口架构](deployment-architecture.md)，在目标设备准备与检查点匹配的 engine。

```bash
# 离线接口自检，不连接 LCM
python3 scripts/selfcheck_deploy.py /path/to/policy.engine

# 订阅状态并推理，不发送 LCM 控制指令
python3 scripts/run_deploy.py --engine /path/to/policy.engine --dry-run
```

启用真实控制前，应在受控条件下核对关节映射、姿态、增益、通信保护与退出行为；具体步骤见 [运行方式](deployment-architecture.md#运行方式)。设备地址与 SSH 账号在自己的本机配置，仓库提供 [SSH 模板](system-provisioning.md#ssh-访问配置)。

## 设计与诊断文档

| 文档 | 内容 |
|---|---|
| [Rough 1 ms 部署](rough1ms-deployment.md) | 当前候选、训练/部署配置与上机流程 |
| [按关节 KD 部署](flat-perjoint-deployment.md) | 12 维 KD、键盘调节与历史验证 |
| [设备软件与硬件参考](nx-inventory.md) | 系统、相机、存储与 USB 掉线诊断 |
| [系统配置与恢复](system-provisioning.md) | pip、PyCUDA、环境检查与 SSH 模板 |
| [TensorRT 链路](tensorrt-pipeline.md) | 最小 MLP 的导出与推理实验，区别于正式策略 |
| [部署架构与 TUI](deployment-architecture.md) | LCM、关节映射、观测、状态机和终端操作 |
| [四元数与关节跟随诊断](flat-motion-diagnosis.md) | 只读实机数据与 CPU 因果对照 |
| [CUDA 生命周期](cuda-context-lifecycle.md) | 控制线程资源释放与退出验证 |
| [历史 Flat25 部署](flat25-deployment.md) | 姿态同步、数值验证、增益差异和成对回退 |
| [新动力学 Flat 部署](flat-e5-deployment.md) | 第 3000 轮接口、握手修复和验证边界 |
