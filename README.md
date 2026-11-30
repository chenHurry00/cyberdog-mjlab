<div align="center">

# CyberDog2 · MJLab

**从四足仿真训练到 Jetson 部署的强化学习工作流**

Flat / Rough PPO · AMP 运动先验 · 轨迹重定向 · ONNX / TensorRT

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&amp;logoColor=white" alt="训练环境 Python 3.11 及以上">
  <img src="https://img.shields.io/badge/MJLab-1.2.0-2563EB" alt="MJLab 1.2.0">
  <img src="https://img.shields.io/badge/MuJoCo-3.5.0-059669" alt="MuJoCo 3.5.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-64748B" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/TensorRT-8.0.1-76B900?logo=nvidia&amp;logoColor=white" alt="参考部署环境 TensorRT 8.0.1">
</p>

<img src="docs/assets/hero.png" width="100%" alt="CyberDog2 模型与仿真、学习、部署工作流">

[实机演示](#实机演示) · [快速开始](#快速开始) · [训练任务](#训练任务) · [Jetson 部署](#jetson-部署) · [文档](docs/README.md)

</div>

## 项目简介

面向 **CyberDog 2** 的盲走策略训练与部署项目。基于 MJLab、MuJoCo 和 RSL-RL，在同一仓库中维护机器人模型、Flat / Rough PPO、AMP 任务、专家轨迹处理，以及 Jetson Xavier NX 上的 TensorRT 推理与 LCM 控制。

| 能力 | 内容 |
|---|---|
| **仿真与模型** | 包内 URDF / MJCF 与网格；固件 PD、误差保护和域随机化 |
| **策略学习** | Flat / Rough PPO 与两套 AMP 任务；检查点恢复、回放和分地形评估 |
| **运动数据** | 足轨迹重定向与低高度专家；两组各 17 段、50 Hz 的 NPZ |
| **目标设备部署** | ONNX → TensorRT → LCM；50 Hz 控制循环与键盘 TUI |

## 实机演示

<p align="center">
  <img src="docs/assets/real-world-preview.gif" width="480" alt="CyberDog2 实机行走与转向演示">
  <br>
  <sub>CyberDog2 · 实机行走与转向</sub>
</p>

<details>
<summary>专家轨迹预览</summary>

<p align="center">
  <img src="docs/assets/motion-preview.gif" width="760" alt="使用包内 CyberDog2 模型回放 25 cm 前进专家轨迹">
  <br>
  <sub>CyberDog2 · 25 cm 前进专家轨迹</sub>
</p>

</details>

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
python scripts/train_cyberdog2.py
```

四个训练入口均默认使用 `cuda:0`，Flat / AMP 默认 4096 个环境，Rough 默认 2048 个；直接运行脚本即可使用对应训练配置。需要调整显存占用时，可通过 `--env.scene.num-envs 1024` 覆盖环境数。回放默认使用 1 个环境。

训练输出位于 `logs/rsl_rl/`，包含检查点、解析后的 `params/` 和源码/资产指纹。完整参数通过各脚本的 `--help` 查看。

## 训练任务

| 任务 ID | 方法 | Actor / Critic / Action | 默认环境数 | 训练入口 |
|---|---|---|---|---|
| `CyberDog2-Flat` | PPO；固件 PD、延迟和域随机化；参考高度 0.25 m | 47 / 74 / 12 | 4096 | `scripts/train_cyberdog2.py` |
| `CyberDog2-Rough` | PPO；平地、起伏、坡道和台阶课程；地形扫描进入 critic | 47 / 261 / 12 | 2048 | `scripts/train_rough_cyberdog2.py` |
| `CyberDog2-AMP-Flat` | AMP；原高度专家与站姿 | 45 / 72 / 12 | 4096 | `scripts/train_amp_cyberdog2.py` |
| `CyberDog2-AMP-Flat-25cm` | AMP；25 cm 专家、站姿与高度目标 | 45 / 72 / 12 | 4096 | `scripts/train_amp25_cyberdog2.py` |

```bash
python scripts/train_amp_cyberdog2.py
python scripts/train_amp25_cyberdog2.py
python scripts/train_rough_cyberdog2.py

# 可选：Rough 从 Flat actor 初始化
python scripts/train_rough_cyberdog2.py \
  --initial-actor "logs/rsl_rl/<flat-experiment>/<run>/model_<iteration>.pt"
```

Flat 以 0.25 m 为参考高度，Rough 在相同执行器与本体观测上增加地形课程。两者 actor 均为 47 维；Rough 的 187 点地形扫描仅进入 critic。AMP 通过片段内相邻状态学习运动先验。配置与结果见 [训练文档](docs/cyberdog2-blind-locomotion/README.md)。

Rough 可从兼容的 Flat actor 初始化，critic 与优化器重新创建；Rough 自身续训使用 `--agent.resume True`。入口会核对源 actor 的观测、动作、关节参考、执行器和物理步长。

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

Rough 使用专用入口，按地形类型、等级和首个回合统计跟踪、通过进度与接触指标：

```bash
python scripts/evaluate_rough_cyberdog2.py \
  --checkpoint-file "logs/rsl_rl/cyberdog2_rough/<run>/model_<iteration>.pt" \
  --output "outputs/rough-evaluation.json" \
  --terrain-level 0
```

使用 `--terrain-level 9` 评估高等级地形，`--randomized` 启用保存的扰动，`--flat` 运行平地回归。Rough 策略回放使用 `scripts/play_cyberdog2.py --task CyberDog2-Rough`。

[地形训练记录](docs/cyberdog2-blind-locomotion/rough-terrain.md)、[高度分析](docs/cyberdog2-blind-locomotion/standing-height.md)和 [步态比较](docs/cyberdog2-blind-locomotion/gait-comparison.md)提供实验配置与结果。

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

参考设备为 Jetson Xavier NX，使用 JetPack 4.6、CUDA 10.2、TensorRT 8.0.1 和系统 Python 3.6。NX 端使用 TensorRT、PyCUDA、NumPy 和 LCM，直接运行部署脚本，无需安装 MJLab 或 PyTorch。

当前部署配置对齐 **Rough 1 ms、第 2000 轮**：actor 47 维、动作 12 维、策略周期 20 ms、KP=30、KD=0.5。engine、参考姿态、归一化与增益成套使用。

### 1. 构建 TensorRT 引擎

训练 runner 保存检查点时会同时导出包含观测归一化的 `policy.onnx`。将所选策略的 ONNX 放到 NX 的仓库根目录，在该目录构建 FP32 引擎：

```bash
/usr/src/tensorrt/bin/trtexec \
  --onnx="policy.onnx" \
  --saveEngine="policy.engine" \
  --workspace=1024 \
  --buildOnly
```

### 2. 自检与启动

以下命令均在 NX 的仓库根目录执行：

```bash
# 离线自检：默认姿态 → 观测 → 策略推理
python3 scripts/selfcheck_deploy.py "policy.engine"

# 只读推理：订阅机器人状态并显示 TUI
python3 scripts/run_deploy.py --engine "policy.engine" --dry-run

# 启动控制：完成握手后进入阻尼模式，通过键盘切换站立与运控
python3 scripts/run_deploy.py --engine "policy.engine"
```

### 3. 键盘操作

| 按键 | 操作 |
|---|---|
| `空格` → 等待约 2 s → `P` | 软启动站立，再进入策略运控 |
| `w` / `s` · `a` / `d` · `q` / `e` | 前后 · 横移 · 转向 |
| `0` · `X` | 指令清零 · 清零并切回阻尼 |
| `[` / `]` · `,` / `.` | 调整 KP · 调整 KD（每次 0.2） |
| `r` · `Esc` / `z` | 重置策略状态 · 退出 |

环境准备见 [NX 系统配置](docs/cyberdog2-nx-deploy/system-provisioning.md)，模型配对见 [Rough 部署配置](docs/cyberdog2-nx-deploy/rough1ms-deployment.md)，接口细节见 [部署架构](docs/cyberdog2-nx-deploy/deployment-architecture.md)。

## 目录结构

```text
src/cyberdog_mjlab/
├── assets/       # CyberDog2 模型、网格与两组专家数据
├── actuators/    # 固件 PD、误差保护与延迟执行器
├── motion/       # 重定向、高度调整与运动回放
└── tasks/        # Flat / Rough / AMP、MDP、检查点与 runner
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

## 许可证

本项目采用 [MIT License](LICENSE)。
