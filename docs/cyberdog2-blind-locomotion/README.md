# CyberDog2 盲走训练

[项目首页](../../README.md) · [文档导航](../README.md)

## 当前实现

仓库包含 CyberDog2 模型、Flat PPO、两套 AMP 任务、重定向专家数据，以及训练、回放、评估和 ONNX 导出入口。运行时资产通过包内相对路径定位，不依赖开发机上的参考仓库。

| 任务 | Actor / Critic / Action | 执行器与数据 |
|---|---|---|
| `CyberDog2-Flat` | 47 / 74 / 12 | 固件显式 PD、误差保护、0～20 ms 动作延迟与域随机化；参考高度 0.25 m |
| `CyberDog2-AMP-Flat` | 45 / 72 / 12 | 原始站姿、包内原高度专家与 AMP |
| `CyberDog2-AMP-Flat-25cm` | 45 / 72 / 12 | 25 cm 站姿/高度目标与低高度专家 |

历史 `CyberDog2-Flat-25cm` 已合并至唯一普通 PPO 任务 `CyberDog2-Flat`；高度作为配置参数。回放历史模型时应同时保留对应的 `params/env.yaml`、`params/agent.yaml`，由配置恢复入口加载历史执行器、站姿和物理周期。

Flat 采用 **1 ms 物理积分、20 ms 策略周期、5 ms 延迟粒度**。新执行器不能直接照搬旧仿真步长：历史策略在显式 20/0.5 PD、关闭误差保护时，5 ms 下 0/8 场景存活，1 ms 下 8/8；这说明零动作站立检查不足以证明策略闭环数值稳定。接触、随机化和取舍见 [sim-to-real 设计](sim2real-randomization.md)。

## 使用入口

安装方法见 [快速开始](../../README.md#快速开始)。

```bash
python scripts/check_cyberdog2.py
python scripts/train_cyberdog2.py
python scripts/train_amp_cyberdog2.py
python scripts/train_amp25_cyberdog2.py
```

`scripts/play_cyberdog2.py` 与 `scripts/evaluate_cyberdog2.py` 使用 `--task` 选择任务，使用 `--checkpoint-file` 指定模型。默认采用保存配置的名义模式；`--randomized` 保留训练扰动。检查点和训练产物由使用者自行生成。

## 历史评估与边界

以下为已有文档中的历史结果，均有各自配置，不能替代当前默认 Flat 的验收。固定八场景覆盖站立、前进两档速度、后退、左右横移与左右转向；每场景 32 环境、20 s，前 2 s 不计速度误差。

| 配置 | 历史结果 | 限制 |
|---|---|---|
| 初版 Flat + 线速度跟踪权重 2 | 两个评估 seed 均通过 8/8，场景存活率 100% | 使用历史理想执行器 |
| 历史 Flat25 | 8/8；站立 24.86 cm、运动 25.02～25.20 cm，最大高度 RMSE 2.22 mm | 单训练 seed，横移欠跟踪 |
| 原 AMP | 8/8；前进 0.6 指令下实测 0.573 m/s | 单训练 seed，站立约 26.79 cm |
| AMP25 | 8/8；前进 0.6 指令下实测 0.575 m/s | 平均高度 23.99～24.47 cm，横移超调，步态模仿仍有差距 |
| 新动力学 Flat E5 | 第 3000 轮完成部署接口和数值验证 | 该记录尚无正式八场景及量化真机行走验收 |

AMP25 的 8/8 只覆盖原速度、存活、高度等门槛，未验收摆动峰值、步频和步幅。同指令测量显示它的抬脚更低、步频更高；应结合 [步态比较](gait-comparison.md) 阅读，不能把该分数解释为专家风格已完整学到。

## 设计与实验记录

| 文档 | 解决的问题 |
|---|---|
| [模型与训练移植](migration.md) | URDF/MJCF 一致性、奖励接口、初版基线与横移诊断 |
| [执行器与域随机化](sim2real-randomization.md) | 固件限幅、延迟、接触、随机化、历史配置与续训 |
| [专家轨迹重定向](amp-retargeting.md) | 形态差异、支撑足锁定、速度约定和数据质量 |
| [AMP 实现与训练](amp-training.md) | 特征接口、奖励混合、片段边界、终止前状态和评估 |
| [默认姿态与高度](standing-height.md) | 25 cm 几何、承重补偿与历史训练结果 |
| [抬脚、步频与步幅](gait-comparison.md) | Flat25 与 AMP25 的实际步态差异 |

原始模型、视频和日志属于未分发的开发归档；包内两组专家数据包含 `manifest.json` 与 `validation.json`。历史仿真通过不等于已消除真机的关节跟随、参数辨识和时延差异。
