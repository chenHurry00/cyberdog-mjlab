# 代码审查（2026-11-28）

## 范围与方法

审查对象：`cyberdog-mjlab` 工作区（`HEAD=db56bf3` 加 18 个未提交文件），包括 `src`、`scripts`、`tests`、`tools`、`deploy`。只读，没有修改任何代码。

方法：

- 静态检查：`pyflakes`；自写 AST 脚本统计函数长度与圈复杂度近似、跨文件 8 行重复窗口、`src` 内定义的引用情况、硬编码主机路径、脚本被文档与测试引用的次数。
- 运行：在 训练工作站 上用干净拷贝跑完整 `unittest`（CPU，限内存）。
- 阅读：执行器、域随机化、课程、地形传感器、部署运行循环与桥接、观测构建。
- 数值核对：部署常量与训练配置逐项比较；armature 对稳定性的影响（见 `timestep-and-training-speed.md` §5.10）。

规模：`src` 4300 行 / 38 文件，`tests` 1938 行 / 10 文件，`scripts` 1829 行 / 17 文件，`deploy` 1222 行 / 13 文件，`tools` 194 行 / 2 文件。

## 总体结论

代码量并不臃肿，静态卫生不错，测试健康；主要问题不在「写了太多代码」，而在：

1. 一个会改变整个步长与增益取舍的建模假设（`armature=0`）；
2. 证据与文档链接不进版本控制；
3. 部署侧缺少对策略输出的最后一道检查；
4. 几处超长函数与严格到易碎的配置加载器；
5. 一批把期望值写死的「一次性」检查脚本。

数据：

| 项 | 结果 |
|---|---|
| 单元测试 | 73 个全部通过，4.5 s，无跳过、无警告，不往仓库目录写文件 |
| pyflakes | 14 条，全是 `import *` 与测试里有意的任务注册导入；这些导入已带 `# noqa: F401`，只是 `pyflakes` 不识别 `noqa`（项目用 ruff），属误报 |
| 跨文件重复 | 只有一处：`tasks/rl_cfg.py` 与 `tasks/amp/rl_cfg.py` 有 13 个重叠窗口 |
| `src` 内无人引用的定义 | 无 |
| 硬编码主机、路径、IP | 3 处（`scripts/run_deploy.py` 2 处、`scripts/selfcheck_deploy.py` 1 处） |

## 发现

状态：全部为「未处理」。用户确认清单各项都可以修改（2026-11-28）；A1（armature）待标定后再定，B6（AMP 去留）、C1（删除 `check_*` 脚本）、A2（证据存放方式）需用户明确决定，其余按建议顺序在隔离副本里改、跑测试、给用户看 diff 后再合并到主线。

### A. 影响结论或安全（优先）

| # | 位置 | 问题 | 证据 | 建议 |
|---|---|---|---|---|
| A1（待标定） | `robot.py`、`tasks/sim2real_cfg.py` 的执行器 `armature=0.0` | 仿真没有电机转子反射惯量，使关节有效惯量偏小，5 ms 下显式 PD 在原增益 kp=30、kd=0.5 失稳，迫使降到 kd=0.10；该值照搬 go2 MoE，CyberDog 的真实值未辨识 | `armature_sweep.log`：armature 0.002 时原增益最坏角落余量 1.30，0.005 时 2.70 | 先由电机参数（转子惯量 × 减速比²）或辨识得到 armature，再决定步长与增益；同时影响 sim2real 保真度 |
| A2 | `.gitignore` 的 `artifacts/` | 文档引用 72 个 `artifacts/...` 路径，其中 0 个被 git 跟踪；结论的证据只存在于 开发工作站 本地磁盘，没有版本、没有备份 | `git ls-files --error-unmatch` 对全部引用路径均失败 | 把体积小的结论性 JSON 与汇总文本放入受跟踪目录（或另建结果仓库），仍忽略 `*.pt`、`*.onnx` |
| A3 | `deploy/cyberdog_deploy/runner.py` 的 `_step_policy`、`bridge.py` 的 `send` | 策略输出没有 `isfinite` 检查，目标角、`kp`、`kd` 没有限幅就发给电机；训练里电机有位置误差钳位，但那是仿真和固件里的保护，NaN 仍会发出 | `_step_policy` 直接 `q_train = DEFAULT + SCALE*action`，`send` 无任何校验 | 在 `_step_policy` 检查有限性，异常时切到阻尼模式；对目标角做关节限位与单步变化量钳位 |
| A4 | `deploy/cyberdog_deploy/config.py` | `DEFAULT_JOINT_POS`、`ACTION_SCALE`、`POLICY_DT` 等与训练配置是手抄的，没有一致性测试 | 我逐项核对目前一致（默认关节角最大差 0.0，动作尺度 0.25，策略周期 0.02，相位周期 0.6，观测项齐全，重力投影公式手推一致）；`tests/test_cyberdog2_deploy*.py` 只把常量当输入，不与训练配置比较 | 加一个测试，从 `cyberdog2_flat_env_cfg()` 读出并与部署常量比较 |

### B. 复杂度与可维护性

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| B1 | `tasks/checkpoint_config.py:45` `_restore`（121 行，圈复杂度近似 41） | 手写的 YAML→dataclass 还原，要求字段集合完全相等；任何新增字段都会让旧检查点加载失败，需手写迁移（新增 `damping_by_type` 时要改两处） | 用显式 schema 版本号与默认值填充，代替字段集相等 |
| B2 | `tasks/env_cfg.py:30` `cyberdog2_base_env_cfg`（307 行）；`scripts/train_cyberdog2.py:42` `train`（134 行，复杂度 21）；`scripts/evaluate_cyberdog2.py:44`（223 行，26）与 `evaluate_rough_cyberdog2.py:45`（188 行，25） | 配置即代码的长函数；`train` 混合校验、溯源、建环境、加载、训练；两个 `evaluate` 结构重复（加载配置、建环境、加载策略、循环场景、汇总） | 拆分配置函数；把 `train` 的校验与溯源抽出；两个评测抽公共骨架 |
| B3 | `tasks/rl_cfg.py` 与 `tasks/amp/rl_cfg.py` | 13 个重叠窗口 | 抽公共基础配置 |
| B4 | `tasks/rough_cfg.py` 的 `TERRAIN_COLUMNS` 与 `tasks/mdp/curriculums.py` 的 `terrain_level_mean` | 地形列到类型的映射有两个来源：手写 10 个名字，和按生成器公式重算；评测脚本只校验列数相等，不校验顺序，改比例后标签会静默错位 | 统一从生成器推导，评测用同一函数 |
| B5 | `actuators/cyberdog_motor.py` 的 `_QuantizedDelayBuffer` | 依赖 mjlab 私有接口（`_sample_lags`、`_delay_buffers`、`generator`、`current_lags`），版本固定在 mjlab 1.2.0；`lag_step != 1` 时先建原生缓冲再丢弃 | 为该依赖加版本断言，或向上游提交可配置的采样粒度 |
| B6 | `tasks/amp/`（1621 行，占 `src` 的 38%） | 与当前盲走目标无关，且最复杂（`rl/auxiliary_ppo.py:17` `update` 255 行、复杂度 38），来自 rsl_rl_amp 的适配（ETH 与 NVIDIA 版权头、BSD-3 完整） | 确认是否仍需要；不用就拆到独立分支或包 |

### C. 一次性与易腐烂的脚本和测试

| # | 位置 | 问题 | 建议 |
|---|---|---|---|
| C1 | `scripts/check_cyberdog2.py`、`check_sim2real_cyberdog2.py`、`check_motion_cyberdog2.py`、`check_amp_cyberdog2.py`（共约 580 行） | GPU 环境的一次性验收，把期望值写死：`check_sim2real_cyberdog2.py:47-48` 的 `bounded(motor.stiffness, 27, 33)`、`bounded(motor.damping, 0.45, 0.55)`，机身质量 3.53～4.53 等；任何有意的配置变更（如 5 ms 的 kd 试验）都会误报失败；`check_amp_cyberdog2.py` 被文档引用 0 次 | 仍有价值的断言改成读配置后并入 `tests/`，其余删除；输出留在结果记录里 |
| C2 | `scripts/evaluate_cyberdog2.py:77-78` | 评测内含 ONNX 导出与数值断言，并把 `exports/` 写进被评测检查点所在的训练日志目录，评测有副作用（评测基线时必须先复制检查点） | 导出与校验独立成脚本，评测只读 |
| C3 | `tools/export_policy_onnx.py`、`tools/trt_infer.py`（194 行） | NX 部署验证工具，各被文档引用 1 次 | 归入 `deploy/` 并写简短说明 |
| C4 | 训练工作站 实验目录里的 `profile_sampling.py` 等（不在仓库） | 其中 cProfile 剖析把 CPU 同步等待记成 `nan_guard` 自耗时，曾误导耗时归因 | 在文档标注「不可用于归因」，或移除 |

### D. 效率

| # | 位置 | 问题 | 数据 | 建议 |
|---|---|---|---|---|
| D1 | `scripts/train_cyberdog2.py:37` `enable_nan_guard: bool = True` | 默认开启每子步状态抓取，偏离 mjlab 默认（关） | 实测约 5%（3.80 对 3.62 s） | 默认关，需要时开 |
| D2 | `actuators/cyberdog_motor.py` | 每个物理子步 `compute` 做 4 次诊断 `copy_`；`CyberDogDelayedActuator.compute` 每步重算 `default_joint_pos - encoder_bias`（只在 reset 时变） | 1 ms 时每轮 480 次，5 ms 时 96 次；GPU 受限时影响小 | 缓存或按需计算 |
| D3 | `tasks/mdp/terrain.py` 的 `ray_heights` | 同一传感器每步被 `base_height_error`（2 次）、`base_height`、`terrain_lost`、`ray_miss_fraction` 重复计算约 5～6 次 | 小 | 每步缓存 |

### E. 小项

- `deploy/cyberdog_deploy/bridge.py:166` 的 `send_damping` 文档写「kd=10」，`config.py:82` 的 `DAMPING_KD = 1.0`，注释过期。
- `runner.py` 混用 `time.time()` 与 `time.monotonic()`，状态过期与站立进度用的是会被时钟调整影响的 `time.time()`。
- `ctrl.mode_request` 等在 TUI 线程与控制循环之间无锁共享，读后清零可能丢请求。
- 部署的 `ctrl.policy_kd` 是统一标量，TUI 的 kd 调节下限为 0.1，不读策略元数据；按关节 kd 或 kd<0.1 都需要改部署。
- 任务 README 由很长的段落堆叠而成，可读性差。

## 做得好的地方

- 73 个测试全部通过，快、无副作用。
- 没有 `src` 内无引用的死函数；硬编码主机路径很少。
- 部署状态机有通信超时、错误标志、状态过期到阻尼模式的兜底；速度命令有 `CommandLimits` 限幅，kp、kd 有范围限制。
- 训练入口对 `initial_actor` 与续训做执行器、步长等兼容校验，并固化源码指纹与 YAML。
- 关节随机化重置在限位内（大腿最大 1.224、小腿最小 −2.133，限位 2.79 与 −2.53）。
- 观测构建与训练一致（重力投影公式手推一致，相位 `period=0.6`、指令范数 <0.1 置零）。

## 未覆盖的范围

- `motion/retarget.py`、`motion/playback.py` 的算法正确性；
- AMP 算法本身；
- 奖励函数的数学正确性（只看了除法保护与重复计算）；
- 线程安全只靠阅读，没有压力测试；
- 没有真机测试。

## 处理进度

第一批已在隔离审查副本 完成（主线未改），80 个测试全部通过（原 73 个，新增 7 个）；新增的安全测试在未修复的代码上会失败（3 个子用例），在修复后通过。待用户批准后合并到主线。

| 项 | 改动 | 状态 |
|---|---|---|
| A3 | `deploy/cyberdog_deploy/runner.py` 的 `_step_policy`：策略输出含非有限值时不下发，回到阻尼模式；新增 `tests/test_cyberdog2_deploy_safety.py` | 隔离副本已完成，待合并 |
| A4 | 新增 `tests/test_cyberdog2_deploy_parity.py`：部署常量与训练配置逐项一致（策略周期、动作尺度、默认关节角、观测布局与相位周期、kp/kd） | 隔离副本已完成，待合并 |
| D1 | `scripts/train_cyberdog2.py` 的 `enable_nan_guard` 默认改为 `False`（需要时 `--enable-nan-guard`） | 隔离副本已完成，待合并 |
| E | `bridge.py` 的 `send_damping` 注释改为引用 `config.DAMPING_KD` | 隔离副本已完成，待合并 |
| E（撤回） | 「测试缺 `# noqa: F401`」是误报：4 处均已带 `noqa`，`pyflakes` 不识别 `noqa`，项目用 ruff | 已更正 |
| C2 | 评测写入被评测检查点目录的 `exports/` | 未改：评测 JSON 记录了 `onnx_path`，部署流程可能依赖它，需用户确认 |
| 其余 | A1、A2、B、C1、C3、C4、D2、D3、E 其余项 | 未处理 |

## 建议的处理顺序

1. 先定 armature（A1），它决定步长与增益；
2. 部署加有限性与限幅检查（A3）与一致性测试（A4）；
3. 把结论性证据纳入版本控制（A2）；
4. 清理 `check_*` 脚本（C1），拆 `evaluate` 的副作用（C2）；
5. 其余按收益逐项做（B、D）。

## 处理进度（2026-11-29，分支 `deploy/rough1ms-20261129`）

| 项 | 状态 |
|---|---|
| A3 部署端缺少策略输出检查 | 已修复：非有限输出时回退到阻尼，`test_cyberdog2_deploy_safety.py` |
| A4 部署常量没有一致性测试 | 已修复：`test_cyberdog2_deploy_parity.py` 对照 Rough 训练配置 |
| E 小项：`send_damping` 注释写 kd=10 | 已修复 |
| E 小项：部署 KD 是统一标量 | 另一会话已改为 12 维按关节下发；本分支默认值改回 Rough 1 ms 的统一 0.5 |
| A1 armature、A2 证据入库、B1～B6、C1～C4、D1～D3、其余 E 项 | 未处理。为保持训练代码与 Rough 1 ms 检查点的冻结源码逐一一致，这次不改训练侧代码（含 D1 NaN 抓取默认值） |
