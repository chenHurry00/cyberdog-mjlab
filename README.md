<div align="center">

# CyberDog2 · MJLab

**从四足仿真训练到 Jetson 部署的强化学习工作流**

Flat PPO · AMP 运动先验 · 轨迹重定向 · ONNX / TensorRT

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="训练环境 Python 3.11 及以上">
  <img src="https://img.shields.io/badge/MJLab-1.2.0-2563EB" alt="MJLab 1.2.0">
  <img src="https://img.shields.io/badge/MuJoCo-3.5.0-059669" alt="MuJoCo 3.5.0">
  <img src="https://img.shields.io/badge/TensorRT-8.0.1-76B900?logo=nvidia&amp;logoColor=white" alt="参考部署环境 TensorRT 8.0.1">
</p>

<img src="docs/assets/hero.png" width="100%" alt="CyberDog2 模型与仿真、学习、部署工作流">

[快速开始](#快速开始) · [训练任务](#训练任务) · [回放与评估](#回放与评估) · [Jetson 部署](#jetson-部署) · [文档](docs/README.md)

</div>

## 项目简介

面向 **CyberDog 2** 的盲走策略训练与部署项目。基于 MJLab、MuJoCo 和 RSL-RL，在同一仓库中维护机器人模型、PPO/AMP 任务、专家轨迹处理，以及 Jetson Xavier NX 上的 TensorRT 推理与 LCM 控制。

| 能力 | 内容 |
|---|---|
| **仿真与模型** | 包内 URDF / MJCF 与网格；固件 PD、误差保护和域随机化 |
| **策略学习** | Flat PPO 与两套 AMP 任务；检查点恢复、回放和固定场景评估 |
| **运动数据** | 足轨迹重定向与低高度专家；两组各 17 段、50 Hz 的 NPZ |
| **目标设备部署** | ONNX → TensorRT → LCM；50 Hz 控制循环与键盘 TUI |

> **验证范围**：仓库保留历史仿真和 NX 数值验证记录。历史任务的评估结果与其保存配置绑定；真机行走、关节跟随和时延仍需针对设备独立验收。检查点、ONNX、engine 和训练日志未随仓库分发。

## 运动预览

<p align="center">
  <img src="docs/assets/motion-preview.gif" width="760" alt="使用包内 CyberDog2 模型回放 25 cm 前进专家轨迹">
  <br>
  <sub>包内 25 cm 前进专家的运动学回放；由模型与 NPZ 数据直接渲染，不代表训练策略或真机表现。</sub>
</p>

## 快速开始

训练环境使用 **Linux、Python ≥3.11 和支持 CUDA 的 NVIDIA GPU**。训练与 Jetson 部署使用不同环境，NX 不需要安装下列训练依赖。

### 1. 安装训练环境

```bash
git clone https://github.com/chenHurry00/cyberdog-mjlab.git
cd "cyberdog-mjlab"

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

核心版本由 [pyproject.toml](pyproject.toml) 固定：MJLab 1.2.0、MuJoCo / mujoco-warp 3.5.0、Warp 1.12.1、RSL-RL 5.0.1。PyTorch 与 CUDA 的组合需适配自己的驱动和硬件。

### 2. 检查模型与数据

```bash
# 专家数据的形状、有限性、骨架与运动学检查
python scripts/check_motion_cyberdog2.py

# 真实 MJLab 环境：动作、接触、观测、奖励与终止接口
python scripts/check_cyberdog2.py --device cuda:0 --num-envs 16
```

### 3. 开始训练

```bash
python scripts/train_cyberdog2.py --device cuda:0
```

训练输出位于 `logs/rsl_rl/`，包含检查点、解析后的 `params/` 和源码/资产指纹。完整参数通过各脚本的 `--help` 查看。

## 训练任务

| 任务 ID | 方法 | Actor / Critic / Action | 训练入口 |
|---|---|---|---|
| `CyberDog2-Flat` | PPO；固件 PD、延迟和域随机化；参考高度 0.25 m | 47 / 74 / 12 | `scripts/train_cyberdog2.py` |
| `CyberDog2-AMP-Flat` | AMP；原高度专家与站姿 | 45 / 72 / 12 | `scripts/train_amp_cyberdog2.py` |
| `CyberDog2-AMP-Flat-25cm` | AMP；25 cm 专家、站姿与高度目标 | 45 / 72 / 12 | `scripts/train_amp25_cyberdog2.py` |

```bash
python scripts/train_amp_cyberdog2.py --device cuda:0
python scripts/train_amp25_cyberdog2.py --device cuda:0
```

普通 PPO 统一使用 `CyberDog2-Flat`，高度作为配置参数；历史 `CyberDog2-Flat-25cm` 已合并。AMP 通过片段内相邻状态学习运动先验，不使用 Flat 的固定相位观测。任务接口、实验结果与限制见 [训练文档](docs/cyberdog2-blind-locomotion/README.md)。

## 回放与评估

将下面的路径替换为自己的检查点，并保留同一训练目录下的 `params/env.yaml` 与 `params/agent.yaml`。若参数文件在其他位置，使用 `--params-dir` 指定。

```bash
# MuJoCo 原生查看器
python scripts/play_cyberdog2.py \
  --checkpoint-file "logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt" \
  --task CyberDog2-Flat

# 固定八场景评估，并导出/核对 ONNX
python scripts/evaluate_cyberdog2.py \
  --checkpoint-file "logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt" \
  --task CyberDog2-Flat

# 无需训练检查点：浏览包内专家轨迹
python scripts/play_motion_cyberdog2.py --port 8081
```

浏览器专家回放地址为 `http://127.0.0.1:8081/`。策略回放可通过 `--viewer viser` 使用浏览器查看器。AMP 检查点必须选择对应的 AMP task；默认回放/评估使用保存配置的名义模式，`--randomized` 保留训练扰动。

历史评估覆盖站立、前进、后退、横移和转向。**速度通过不等于步态模仿通过**：AMP25 的高度偏差、步频与抬脚差异记录在 [高度分析](docs/cyberdog2-blind-locomotion/standing-height.md) 和 [步态比较](docs/cyberdog2-blind-locomotion/gait-comparison.md)。

## Jetson 部署

```text
MJLab / RSL-RL           保存的 actor 与归一化
       ↓
     ONNX               固定输入，核对数值与元数据
       ↓
TensorRT FP32           在目标 Jetson 上构建 engine
       ↓
LCM + 键盘 TUI          观测 → 推理 → 关节目标，50 Hz
```

参考设备为 Jetson Xavier NX，使用 JetPack 4.6、CUDA 10.2、TensorRT 8.0.1 和系统 Python 3.6。部署环境依赖 PyCUDA、NumPy 和 LCM；恢复步骤见 [系统配置](docs/cyberdog2-nx-deploy/system-provisioning.md)。

当前部署观测为 **Flat 47 维**，动作 12 维。开始真实控制前，需配对检查 engine、参考姿态、关节顺序、归一化和增益；先进行离线自检：

```bash
python3 scripts/selfcheck_deploy.py /path/to/policy.engine
```

控制入口、只推理模式、操作按键与验证边界见 [部署指南](docs/cyberdog2-nx-deploy/README.md)。`tools/export_policy_onnx.py` 生成的是链路测试用最小 MLP；正式策略通过训练 runner / 评估入口导出。

## 目录结构

```text
src/cyberdog_mjlab/
├── assets/       # CyberDog2 模型、网格与两组专家数据
├── actuators/    # 固件 PD、误差保护与延迟执行器
├── motion/       # 重定向、高度调整与运动回放
└── tasks/        # Flat / AMP、MDP、检查点与 runner
deploy/           # TensorRT、LCM、状态机与 TUI
scripts/          # 训练、检查、评估与部署入口
tests/            # 模型、数据、算法与部署回归
tools/            # 最小 ONNX / TensorRT 链路工具
docs/             # 设计说明、实验记录与部署文档
```

## 文档与参考

- [文档导航](docs/README.md)：按训练、动力学、数据和部署路线阅读。
- [MJLab](https://github.com/mujocolab/mjlab)、[MuJoCo](https://github.com/google-deepmind/mujoco) 与 [RSL-RL](https://github.com/leggedrobotics/rsl_rl)：仿真与强化学习基础。
- [数据说明](src/cyberdog_mjlab/assets/motions/cyberdog2/README.md)与 [25 cm 数据说明](src/cyberdog_mjlab/assets/motions/cyberdog2_25cm/README.md)：来源、坐标约定和质量边界。

相关源码保留上游版权声明。仓库尚未声明统一许可证；代码、机器人模型和数据的再分发权限需分别核对其上游授权。
