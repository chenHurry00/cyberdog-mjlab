# Flat KP30、分关节KD第3000轮部署

2026-11-29按用户要求，仅处理部署，将 `experiments/flat_5ms_perjoint_20261128_2020/logs/rsl_rl/cyberdog2_flat/2026-11-28_20-48-49_flat5ms_perjoint_s42/model_3000.pt` 部署到 `目标 NX`（目标 NX）。检查点SHA256为 `7f28d9555955054aa0d247cd7bb1f3aa71eea7e9df552032a1b4ac8d524b2e7d`，训练已正常结束；没有修改本地或训练机的训练源码、参数和进程。本轮开始和结束的本地 `src/`、`scripts/` Python文件哈希一致。

## 当前运行

- tmux：`deploy`，窗口 `Flat-KP30-KDjoint-3000`；`目标 NX` 登录后执行 `tmux attach -t deploy`。
- 引擎：`/SDCARD/deploy/policy_flat5ms_perjoint_3000_fp32.engine`；启动验收进程，实际进程命令已核对，初始为零速阻尼，没有发送站立或运控按键。
- 运控KP为30；KD按每腿髋/大腿/小腿为 **0.30/0.15/0.08**。部署端使用训练顺序的12维KD，经关节映射转为SDK顺序后发送，不将训练配置中的占位damping=0.15当作全关节值。
- 用户要求逗号/句号分度值为0.2，已实现各关节KD分别减/加0.2，范围0～5，界面显示两位小数。默认值保持上述训练值；例如句号一次显示0.50/0.35/0.28。逗号减至下限时各关节分别钳位。
- 空格软启动站立，约2秒后P进入运控；w/s、a/d、q/e分别调整前后/横移/转向；数字0清零指令，X清零回阻尼。软站立60/2和阻尼0/1沿用原设置。

模型接口核对：47维actor、12维动作、0.25动作尺度、20 ms策略周期、0.6 s相位、0.1静止阈值；默认关节角与部署一致。原训练为5 ms×4、armature=0，动作延迟0/5/10/15/20 ms；部署不额外叠加仿真延迟。

## 验证与边界

| 检查 | 结果 |
|---|---|
| 原始actor→ONNX，128输入 | 最大绝对误差7.0967e-7，opset11，CPU导出，完整加载归一化 |
| NX FP32→原始actor，128输入 | 最大7.1526e-7，平均1.0024e-7 |
| NX推理时间 | 中位0.625 ms，P99 0.762 ms |
| 离线控制链 | 47→12、默认角、SDK映射、12关节KD发送与CUDA释放通过，不创建LCM连接 |
| 自动化部署回归 | 本地23项、NX上11项通过，包含KD顺序、默认值、±0.2、非负下限、零速按键与显示精度 |
| 最终3秒只读LCM | 150指令、1501状态，50.0002 Hz；全部目标位置/速度/前馈力矩为0，kp=0/kd=1，无BIT1通信超时 |

仍有0x1c/0x1d历史钳位/发送间隔警告，不能称错误位全零。未验证这个检查点的真机站立或行走；阻尼模式不会发送运控KD，分关节KD发送仅在不联网的离线控制链中核验。

安装脚本初次使用了Python3.6不支持的 `subprocess(..., text=True)`，尚未安装文件便失败；随后旧启动器短暂以零速阻尼运行，已通过z正常退出。改为 `universal_newlines=True` 后安装并重启，实际新引擎命令、分关节KD界面和只读阻尼验收均已核对。

## 产物与回退

检查点、原始params、导出脚本、ONNX参考输入输出、NX engine、数值/启动验证、源码哈希与备份均位于 `artifacts/cyberdog2-flat5ms-perjoint-3000-deployment/`（开发归档）。详细标识见 `artifacts/cyberdog2-flat5ms-perjoint-3000-deployment/deployment/flat5ms_perjoint_3000.deployment-manifest.json`（开发归档）。一次性导出和验收脚本只在忽略的artifacts及远端隔离目录，未混入源码。

旧E5引擎 `/SDCARD/deploy/policy_flat_e5_3000_fp32.engine` 保留；切换前config、runner、tui、启动器备份在 `/SDCARD/deploy/backups/before-flat5ms-perjoint-3000/`。回退须先正常退出deploy，再成套恢复这四个文件及旧引擎启动参数，避免旧模型配新KD。
