# CyberDog2 AMP Flat 移植与训练

目标是在保留 Flat PPO 基线的基础上，加入独立 `CyberDog2-AMP-Flat`，使用已 review 的 CyberDog2 数据，在 `ssh "<training-host>"` 的 训练容器训练。

首轮契约：actor/critic/action 为 45/72/12，判别器状态 195、相邻帧 390；策略 50 Hz，不含固定相位或步态奖励。仅使用七段标准速度专家，片段内采样，不跨重置或轨迹边界拼接 AMP 状态。优化器使用终止前真实状态计算判别器奖励，超时保持 PPO 的时间截断处理。

验收先做 CPU 特征/采样/奖励混合与续训回归，再做目标 L20 的短训练、检查点/ONNX 验证；正式作业在 tmux 后台运行，仅在预定 500/1000/2000/4000 更新节点或异常退出时检查。奖励不是行为验收指标，仍采用 Flat 的固定八场景评估。

历史依赖为 MJLab 1.2.0、MuJoCo/mujoco-warp 3.5.0、Warp 1.12.1、RSL-RL 5.0.1。正式训练在独立 L20 环境进行，项目路径与 Python 环境由使用者配置。

## 实现与数据边界

AMP 代码移植至 `src/cyberdog_mjlab/tasks/amp/`，复用现有 CyberDog2 模型、Flat MDP、配置恢复和导出入口；保留参考算法的 BSD 版权声明。普通 Flat 仍调用原 PPO runner。判别器结构为 1024/512，actor/critic 为 512/256/128；执行频率 50 Hz，Kp/Kd 为 20/0.5、力矩上限 12 Nm、动作缩放 0.25。

训练不含相位观测、固定步态或抬脚奖励。线/角速度跟踪权重为 5/2；混合奖励为 `0.8 * task + 0.2 * amp`，其中 `amp = 0.2 * max(0, 1 - 0.25 * (D - 1)^2)`。任务奖励已由环境乘 dt，判别器奖励按参考实现每控制步计算；日志分别记录实际加权贡献并校验总和，不能仅比较配置系数。

七段标准速度专家共 1242 帧，使用包内 v2 数据（提交 `c0665e2`）。等概率选片段，再在合法连续时间范围采样相邻状态，位置/速度线性插值、姿态 SLERP；默认排除全部 `*_fast*.npz`。预加载 200000 个相邻状态对，replay 容量 100000。片段端点不循环，终止步使用 reset 前物理状态；续训恢复判别器、归一化器和优化器，replay 从新 rollout 重建。

## 启动前证据

| 检查 | 结果 | 本地证据 |
|---|---|---|
| CPU 回归 | 17 项通过，含真实 PPO/判别器更新、数据边界、续训及 Flat 隔离 | `artifacts/cyberdog2-retarget/L20 训练机-tests-v2.log` |
| L20 GPU 环境 | 专家/在线特征最大误差 `1.90735e-6`，80 次超时；reset 前捕获通过 | `artifacts/cyberdog2-retarget/L20 训练机-environment-check.log` |
| 短训练 | 128 环境、1 s episode、10 轮，退出码 0，判别器/PPO loss 有限 | `artifacts/cyberdog2-amp/smoke-control/train.log` |
| 检查点与推理 | discriminator、normalizer、spec、optimizer 完整，100 步 actor-only 回放完成 | `artifacts/cyberdog2-amp/validation/{checkpoint,play}.log` |
| 导出/评估链路 | ONNX 最大误差 `8.94070e-8`，任务奖励汇总误差 `4.47e-8` | `artifacts/cyberdog2-amp/validation/evaluation.json` |
| 完整续训 | 从 `model_9.pt` 接第 10、11 轮，退出码 0 | `artifacts/cyberdog2-amp/validation/resume.log` |
| 静态检查 | 23 个相关 Python 文件 Ruff 和格式检查通过 | `uvx ruff check/format --check` |

短策略八场景只有站立通过，实际主要站立；这些检查只支持训练链路可用，不能证明已学会行走。正式训练后继续用原固定八场景检查跟踪、存活、足滑和力矩，而非仅按训练回报选模型。

续训控制命令首次漏传 `--agent.resume` 的布尔值，CLI 在创建环境前拒绝；改为 `--agent.resume True` 后续训完成。归档的 `validation/exit_code=2` 属于该首次控制脚本，成功重试的权威状态是 `validation/resume_exit_code=0`，回放与评估无需重复执行。

## L20 正式作业

- 训练设备为 NVIDIA L20，进程内使用 `cuda:0`。
- 专用 tmux server `cyberdog-mjlab`，会话 `cyberdog2-amp-flat-L20 训练机`，不占用其他用户的默认 server。
- 启动脚本 `control/train.sh`；本地副本 `artifacts/cyberdog2-amp/control/train.sh`。
- 4096 环境、20 s episode、24 步 rollout、seed 42、从头训练 4001 次更新（编号 0..4000）、每 500 轮保存。
- 控制目录 `logs/amp_flat_l20_control/`：`train.log`、`launch.json`、`source_snapshot.tar.gz`；作业结束写 `exit_code` 并发出 tmux `amp-flat-done` 信号。
- 训练目录 `logs/rsl_rl/cyberdog2_amp_flat/2026-11-25_12-59-56_amp_flat_l20_seed42/`；保存解析后的 YAML、包内全部资产 SHA256、依赖版本与 GPU 信息。
- AMP 实现使用未提交工作区，数据已提交；`launch.json` 额外覆盖脚本指纹，源码快照随作业保留。没有提交其他 agent 的部署代码或修改其文档。

仅检查启动一次以及 500/1000/2000/4000 更新节点或异常退出，不轮询中间日志，不在等待期间修改训练参数。作业现已正常结束，完成 4001 次更新，耗时 **01:43:34**，退出码 0；最终模型为 `model_4000.pt`，损失有限。本地模型、训练日志及结束状态归档在 `artifacts/cyberdog2-amp/formal/`。

## 最终行为评估与播放

最终检查点在每场景 32 环境、20 s、评估 seed2026、无指令放大条件下通过 **8/8** 固定场景，所有场景存活率 100%，无力矩饱和。前进 0.6 m/s 指令下实际均速 0.573 m/s，后退 -0.3 时为 -0.332 m/s，左右横移 0.2 时分别为 0.238/-0.226 m/s；最大足滑 0.0741 m/s，ONNX 最大误差 `8.94e-8`。这是单训练 seed 的名义平地结果，尚无真机结论。

平均机身高度随场景为 0.2507～0.2679 m，其中站立 **0.26788 m**、前进 0.3 时 **0.26501 m**。这轮 AMP 使用原专家轨迹与原姿态参考，没有显式 25 cm 高度奖励，因此不能作为低站姿训练结果。

历史评估报告位于开发归档 `artifacts/cyberdog2-amp/final-evaluation/`。原 AMP 的闭环播放已验证；观察机身高度后另行制作 25 cm 专家轨迹，见 [专家数据](amp-retargeting.md#25-cm-专家轨迹)。

## 25 cm AMP 训练

用户已观看并接受低高度专家轨迹，授权开始 AMP 训练。新增独立任务 `CyberDog2-AMP-Flat-25cm`，复用原 AMP 的网络、算法、奖励混合与速度范围；使用七段标准速度的 `cyberdog2_25cm` 数据，从头训练，避免将旧策略的约27 cm动作参考套到新高度。

与已确认的 Flat25 共用25 cm姿态、reset Z=0.254 m、`-0.5*((h-0.25)/0.025)^2` 高度惩罚和高度指标，原AMP其余奖励全部保留。任务总奖励在环境中乘dt=0.02，AMP混合后高度贡献再乘0.8；偏差2.5 cm时每步实际高度贡献为-0.008。观测/动作保持45/72/12，判别器195维，未增加仿真高度真值到actor。

数据路径采用包相对定位，可随源码复制或wheel安装；原AMP默认数据和参数保留。验收沿用原八场景，同时要求站立平均高度误差≤1 cm、RMSE≤1.5 cm；运动平均误差≤1.5 cm、RMSE≤2.5 cm。

AMP25 使用独立 L20 训练环境。CPU 回归、GPU 专家/在线特征与终态检查、短训练、推理和导出验证通过。正式训练以 4096 环境、24 步 rollout、seed 42 完成 4001 次更新，耗时 1:45:33，退出码 0；最终模型通过 8/8 固定场景。500/1000/2000/4000 节点各检查一次，训练期间参数保持冻结。

| 25 cm AMP 启动检查 | 结果 | 本地证据 |
|---|---|---|
| CPU回归 | 24项通过，包含低专家选择、原任务隔离、低高度配置恢复、真实AMP更新/续训 | `artifacts/cyberdog2-amp25/verify/tests.log` |
| 真实GPU接口 | 专家/在线195维误差 `1.66893e-6`，80次超时，终止前状态捕获与奖励汇总通过 | `verify/environment.log` |
| 短训练 | 128环境、1 s episode、10轮，退出码0，PPO/AMP损失有限，记录高度指标 | `verify/smoke/train.log` |
| 检查点/推理 | 判别器、normalizer、optimizer与spec完整；恢复25 cm目标、低姿态和包内专家，100步回放完成 | `validation/{checkpoint,play}.log` |
| 导出/评估 | ONNX误差 `8.94e-8`；8场景高度目标均为0.25 m，逐项任务奖励汇总误差<1e-6 | `validation/evaluation.json` |
| 完整续训 | 接续第10、11轮，退出码0 | `validation/{resume.log,exit_code}` |

短策略8场景仅通过站立，平均高度约23.93～24.11 cm，尚不能证明低高度行走已成功。以上验证通过后启动正式训练；tmux server `cyberdog-mjlab`，会话 `cyberdog2-amp25-flat-L20 训练机`。控制目录为 `logs/amp25_l20_control/`，保存训练日志、结束状态、启动指纹与源码快照；本地控制脚本为 `artifacts/cyberdog2-amp25/control/`。正式作业期间源代码冻结，保留旧AMP播放和其他agent的部署代码。

实际训练目录为 `logs/rsl_rl/cyberdog2_amp_flat25/2026-11-25_15-58-45_amp25_flat_l20_seed42/`。首次启动检查已到第18轮，日志损失/奖励有限、尚无结束状态，ETA约1 h 42 min；这是启动吞吐估计，不是完成时间承诺。源码快照、解析后的参数和依赖清单已回收到 `artifacts/cyberdog2-amp25/formal/`，88个运行文件SHA256与本地一致。

独立会话 `cyberdog2-amp25-checkpoints` 已启动事件监控，只在预定模型完成写入或训练退出后响应；每节点执行一次32环境、20 s、八场景速度/高度评估，结果写入 `logs/amp25_l20_control/evaluations/` 和 `checkpoint_status.json`。已核对训练和监控子进程都使用指定GPU2，不依赖tmux server原有环境。训练结束写 `exit_code` 并发出 `amp25-flat-done` 信号。

### 中期评估

用户主动询问状态时，作业仍正常运行，无结束状态；一次性状态读取到第1966/4001轮，已用时51:53，日志ETA为53:39。该查询是用户请求的即时状态检查，未轮询后续日志或修改参数。

预定500轮评估通过5/8，1000轮已通过8/8。1000轮评估各场景存活率100%，无力矩饱和，最大足滑0.0909 m/s，ONNX误差 `1.49e-7`。站立平均高度24.59 cm，全部场景平均高度24.23～24.91 cm，最大高度RMSE 7.80 mm，满足预设门槛但仍略低于25 cm。速度细节如下：

| 场景 | 指令 | 实际同向平均速度 |
|---|---:|---:|
| 前进低速 | 0.3 m/s | 0.295 m/s |
| 前进 | 0.6 m/s | 0.562 m/s |
| 后退 | -0.3 m/s | -0.302 m/s |
| 左移 | 0.2 m/s | 0.276 m/s |
| 右移 | -0.2 m/s | -0.234 m/s |
| 左转 | 0.5 rad/s | 0.378 rad/s |
| 右转 | -0.5 rad/s | -0.367 rad/s |

直线跟踪已经较好，横移仍有超调、转向偏慢；8/8是既定容差内的中期结果，不代表精确跟踪或最终模型稳定。评估已回收到 `artifacts/cyberdog2-amp25/formal/evaluations/`，节点状态为 `formal/checkpoint_status.json`。此后按原计划完成2000/4000节点检查，未追加训练或调整参数。

### AMP25 最终结果与播放

最终 `model_4000.pt` 在seed2026、每场景32环境、20 s、无指令放大的八场景评估全部通过；500/1000/2000/4000节点分别通过5/8、8/8、8/8、8/8。全场景存活率100%，无力矩饱和，最大足滑0.0743 m/s，ONNX最大输出误差 `1.49e-7`。

| 场景 | 指令 | 实际同向平均速度 | 平均机身高度 cm |
|---|---:|---:|---:|
| 站立 | 0 | 约0 | 24.467 |
| 前进低速 | 0.3 m/s | 0.281 m/s | 24.247 |
| 前进 | 0.6 m/s | 0.575 m/s | 24.368 |
| 后退 | -0.3 m/s | -0.306 m/s | 24.420 |
| 左移 | 0.2 m/s | 0.243 m/s | 24.338 |
| 右移 | -0.2 m/s | -0.232 m/s | 24.466 |
| 左转 | 0.5 rad/s | 0.501 rad/s | 24.051 |
| 右转 | -0.5 rad/s | -0.445 rad/s | 23.989 |

高度满足预设容差，但全场景平均高度23.99～24.47 cm，仍比25 cm目标低约0.53～1.01 cm，最大高度RMSE为10.13 mm。不能将任务名、专家平均高度或8/8通过解释为实际精确站在25 cm；与Flat25相比，这轮AMP的高度误差更大。横移仍超调，右转仍偏慢。当前是单训练seed的名义平地仿真证据，没有真机结论。

已回收最终模型、保存的配置与ONNX至 `artifacts/cyberdog2-amp25/formal/final/`，全部节点评估位于 `formal/evaluations/`，训练日志和结束状态位于 `formal/`。本地最终模型SHA256与评估报告一致：`cd5b861c8d39ce245473de2a6eee06762695e0eb6b508dce381948ef05eba612`。

最终策略已使用相同训练配置完成闭环仿真播放，默认前进 0.3 m/s，确认浏览器 Running、步数递增和机器人显示正常。播放控制脚本与日志保存在开发归档，不提供依赖个人隧道或容器地址的访问入口。