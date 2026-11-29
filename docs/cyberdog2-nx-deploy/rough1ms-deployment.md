# Rough 1 ms 第 2000 轮部署准备

2026-11-29，用户决定以 Rough＋1 ms 作为下一次上真机的版本。依据是部署候选统一比较：6 个候选用同一 8 场景判据评测，只有它和 Flat E5 在随机化下也 8/8，平顺度四项最好，而且与部署端常量一致，见 [rough-terrain.md](../cyberdog2-blind-locomotion/rough-terrain.md#部署候选统一比较2026-11-29)。本页记录部署端改动与验证；**NX 上尚未构建 engine，也未上机。**

## 目标检查点

| 项 | 值 |
|---|---|
| 训练目录 | `$PROJECT_ROOT/experiments/rough_curriculum_20261128_153746` |
| 检查点 | `logs/rsl_rl/cyberdog2_rough/2026-11-28_15-42-28_curriculum_resume500_s42/model_2000.pt` |
| SHA256 | `f132672453884a4331e3849246ad832138776b67a81f4b2088b6995b44265970` |
| 训练代码 | 冻结源码 107 个文件，与分支 `deploy/rough1ms-20261129` 的 `src/`、`scripts/` 逐一哈希一致 |
| ONNX | 同目录 `exports/model_2000/policy.onnx`，与原始 actor 的最大绝对误差 1.19e-7（评测脚本导出） |

## 接口核对（训练 `params/env.yaml` 对照部署 `config.py`）

| 项 | 训练 | 部署 |
|---|---|---|
| actor 观测 | 47 维：角速度、重力、指令、相位（0.6 s，指令小于 0.1 时置零）、关节位置、关节速度、上一步动作 | `OBS_DIM=47`，`PHASE_PERIOD=0.6`，`PHASE_STAND_THRESHOLD=0.1` |
| 策略周期 | 1 ms × 20 = 0.02 s | `POLICY_DT=0.02` |
| 动作 | 尺度 0.25，叠加默认角 | `ACTION_SCALE=0.25` |
| 默认关节角 | 髋 ∓0.10945、大腿 0.81598、小腿 −1.42166 | 相同（按 env.yaml 精度） |
| PD | kp 30、kd 0.5（统一），位置误差钳位 8°/10°/12°，力矩上限 12 N·m | `POLICY_KP=30`，**`POLICY_KD=(0.5,)*12`** |

训练含 0～20 ms 随机动作延迟和域随机化；部署端不再额外叠加延迟。

## 部署端改动（相对上一版 Flat 按关节 KD 部署）

1. `config.py`：`POLICY_KD` 从 `(0.30, 0.15, 0.08) * 4` 改为 `(0.5,) * 12`。保留 12 维按关节下发的能力，以及 ±0.2 的键盘调节。
2. `runner.py`：策略输出出现 NaN/Inf 时不下发目标，立即切到阻尼模式（代码审查 A3）。
3. `bridge.py`：`send_damping` 的注释改为引用 `config.DAMPING_KD`（原注释写的 kd=10 已过期）。
4. 测试：
   - 新增 `test_cyberdog2_deploy_parity.py`：部署常量对照 Rough 训练配置，检查周期、动作尺度、默认角、观测布局与相位、kp/kd，覆盖代码审查 A4；
   - 新增 `test_cyberdog2_deploy_safety.py`：非有限输出回退到阻尼，有限输出正常下发；
   - `test_cyberdog2_deploy_gains.py` 改为相对 `config.POLICY_KD` 验证，不再写死某一检查点的 KD。

验证：在干净副本上 CPU 运行全部 86 项单元测试，全部通过。

## 上机步骤（待执行）

1. 用上面的 ONNX 在 NX 上构建 FP32 engine，并与原始 actor 做数值比对（流程同 [flat-perjoint-deployment.md](./flat-perjoint-deployment.md)）；
2. 先备份 目标 NX 上当前的 `config.py`、`runner.py`、`tui.py`、`bridge.py` 和启动器，再成套替换为本分支的版本；
3. 只读阻尼验收（约 50 Hz、零目标、无通信超时）后，由用户控制站立和行走。

## 已知限制

- 楼梯能力：0.3 m/s 直行在 3.4 cm 及以上的台阶全部失败，只适合平地、小坡和 2～3 cm 的起伏。
- 仿真结果，未经真机验证；armature=0 未辨识（`timestep-and-training-speed.md` §5.10）。
- 回退：这一版要求 KD 统一为 0.5。回退到 Flat 按关节 KD 版本时，必须把引擎和部署配置成套恢复，避免模型和 KD 错配。
