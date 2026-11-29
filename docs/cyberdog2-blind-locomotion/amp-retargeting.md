# Go2 AMP 与 CyberDog2 动作重定向评估

轨迹重定向、运动学回放及数据 review 已完成；用户确认预览可接受，并要求提交数据后在 `ssh "<training-host>"` 的 训练容器开始 AMP 移植和训练。参考任务为本机 `go2_mjlab` 的 `Unitree-Go2-AMP-Loco`。

当前实现方案：直接使用已核验的 17 段 Go2 非跳跃 NPZ，采用已有工具的“足端目标→IK”流程，在 MuJoCo 中匹配 CyberDog2 的关节顺序、腿长及站姿，校正源动作的地面压入与支撑足滑，重新生成 50 Hz 刚体位姿和速度。验证包括限位、IK 残差、接触与非足部碰撞、连续性及速度/FK 一致性；播放只证明轨迹运动学结果，不能替代动力学跟踪验证。

## 已交付的数据与 Review

数据纳入 `src/cyberdog_mjlab/assets/motions/cyberdog2/`，共 17 段、3740 帧、约 2.9 MiB，包含 provenance manifest 和独立导出检查 `validation.json`。wheel 同时携带 NPZ 与说明，训练不引用开发机或 Go2 仓库路径。

- 全部文件哈希匹配；重建 FK 的最大刚体位置误差 `4.49e-7 m`，保存速度与重算位置差分最大偏差 `3.50e-5`。
- 最大 IK 残差 `1.54e-5 m`，没有非足部穿地；根高度范围约 0.251～0.299 m，最大关节速度 16.01 rad/s。
- forward_fast、forward_faster、left_fast、right_fast 的最小硬限位余量为 0.01 rad。保留这些数据，首轮 AMP 仅选择 stance/forward/backward/left/right/turn_left/turn_right 七段，其余动作不默认采样。
- 11 项测试通过，包含接触落足点、可达目标 IK、世界系刚体速度和骨架往返检查。现有 Flat 测试仍通过。
- 用户已经观看并确认前进/横移/转向视频；浏览器可切换全部 17 段。播放器结束后从首帧重放，不承诺片段首尾连续，训练不跨片段边界采样。

运动学支撑足滑接近零来自落足点锁定，不能作为动力学或真机成功证据；没有验证逆动力学力矩、摩擦锥和电机能力。首次 AMP 训练先使用标准速度子集，避免用近限位高速动作掩盖实现问题。

### 在线特征一致性修正

在 L20 训练机 真实场景核对时发现 v1 的端点角速度问题：关节速度采用二阶差分，而 body 角速度端点采用一阶差分，导致同一帧写入物理场景后，局部角速度不一致，个别片段端点可接近 2 rad/s。此前的静态位置/FK 与常角速度测试无法发现该问题。

v2 保持全部位姿与接触轨迹不变，改为二阶广义速度加目标 MuJoCo link 雅可比传播。更新全部 17 段文件、哈希及独立验证结果，并增加加速关节端点回归；真实 GPU 场景抽样包含首尾帧，195 维特征最大偏差降至 `1.91e-6`。在线检查阈值收紧至 `1e-4`，完整 CPU 测试增至 17 项通过；AMP 必须使用 v2 数据。

复现：`python scripts/check_motion_cyberdog2.py`；播放：`python scripts/play_motion_cyberdog2.py`。离屏视频 `artifacts/cyberdog2-retarget/preview.mp4`，实时服务是 训练工作站 tmux `cyberdog2-motion-play`，本次本机地址 `http://127.0.0.1:8081/`。此前的 Flat Viser 会话保留。

## 25 cm 专家轨迹

用户观看完成训练的 AMP 后认为机身偏高，要求制作 0.25 m 轨迹。新数据位于 `src/cyberdog_mjlab/assets/motions/cyberdog2_25cm/`，独立保留 17 段、3740 帧、50 Hz；原 v2 数据和已完成训练的源码均未覆盖。25 cm 定义为**每段 trunk 原点离地高度的平均值**，保留原上下起伏，不将所有帧压平。

以已核验 v2 轨迹为输入，保持原 root XY、根朝向、逐帧足端目标与接触标签；每段 root Z 减去其原平均值再加 0.25，求解时固定此 Z，只优化 12 关节。随后在目标模型上重新计算全部 body 位姿、关节速度和 Jacobian 刚体速度。输入文件与 manifest 的 SHA256、处理代码 SHA256、输出哈希和逐片段报告均进入新 manifest。实现复用原 IK/FK/编码与质量检查，原 Go2 重定向入口默认行为保留。

| 标准片段 | 原平均高度 cm | 新平均高度 cm | 新逐帧范围 cm |
|---|---:|---:|---:|
| stance | 27.107 | 25.000 | 24.988～25.013 |
| forward | 27.697 | 25.000 | 24.410～25.251 |
| backward | 27.253 | 25.000 | 24.817～25.234 |
| left | 27.379 | 25.000 | 24.773～25.112 |
| right | 27.403 | 25.000 | 24.754～25.142 |
| turn_left | 27.176 | 25.000 | 24.855～25.093 |
| turn_right | 27.179 | 25.000 | 24.854～25.098 |

全部 17 段运动学检查与独立导出检查通过：最大 IK 误差 `9.72e-7 m`，最小硬限位余量 `0.226 rad`，最大关节速度 `13.37 rad/s`，没有非足部穿地。独立 FK 最大位置误差 `2.39e-7 m`，Jacobian 速度最大误差 `9.55e-7`，支撑足滑 P95 的片段最大值 `4.54e-6 m/s`。对原文件逐一比较确认足端目标/接触、root XY、帧率与骨架顺序完全一致；根四元数仅有 MuJoCo 重新归一化造成的浮点差异（最大 `5.97e-8`）。两项新增回归覆盖降高度后的固定根 IK 与导出不改落足点/源数据，原四项运动测试继续通过。wheel 验证包含全部17段及3个说明/元数据文件。

高速动作保留原有较大起伏，全部动作的高度范围为 22.72～27.26 cm；首轮低高度 AMP 仍只选七段标准动作。运动学支撑足锁定不能证明动力学可跟踪，尚未验证力矩、摩擦锥或真机。数据交付时未改动原AMP或启动训练；用户观看确认后，已将该数据与25 cm姿态参考/高度奖励用于独立 `CyberDog2-AMP-Flat-25cm`，在L20容器启动正式训练，详见 [amp-training.md](amp-training.md#25-cm-amp-训练)。

历史生成与验证在独立 L20 训练环境执行。包内入口如下：

```bash
python scripts/reheight_motion_cyberdog2.py
python scripts/check_motion_cyberdog2.py --motion-dir src/cyberdog_mjlab/assets/motions/cyberdog2_25cm
python scripts/play_motion_cyberdog2.py --motion-dir src/cyberdog_mjlab/assets/motions/cyberdog2_25cm --port 8081
```

播放器可以切换全部 17 段并显示实时机身高度。跟随相机曾出现双重平移：Viser 设置 position 会同步移动 look_at，应先保存本帧 look_at 目标，否则播放数个循环后镜头会偏离机器人。当前播放器已包含该修复。

本地产物 `artifacts/cyberdog2-retarget-25cm/` 包含原数据比较报告、打包检查、浏览器截图和 `height25-preview.mp4`（前进/左移/左转）。数据自身的权威质量报告为新资产目录中的 `manifest.json`、`validation.json`。

## 观测维度为何不同

| 接口 | CyberDog2 Flat PPO | 参考 Go2 AMP |
|---|---:|---:|
| Actor | 47 | 45 |
| Critic | 74 | 72 |
| 动作 | 12 | 12 |

相差的是 `sin(phase)` 和 `cos(phase)` 两项周期相位。Flat 用 0.6 s 相位配合对角步态奖励；参考 AMP 去掉相位观测和固定步态奖励，以专家运动作为动作风格先验。AMP 算法并不要求 45 维，后续可以选择保留相位以便暖启动，或使用 45 维重新训练；47 维网络不能原样加载到 45 维网络。

AMP 专家特征与上述 actor 输入是两个接口：当前判别器每帧使用 13 个刚体（根加 12 个髋/大腿/小腿）各 15 维，共 195 维；相邻帧输入 390 维。包含 anchor 相对位置、6D 姿态、各 body 局部线速度和角速度。

## 现有 Go2 NPZ 不能原样使用

参考目录：`$REFERENCE_ROOT/go2_mjlab/src/assets/motions/go2/`。默认加载排除 `go2_jump_*.npz`，实际选中 17 段、3740 帧、50 Hz；父层 canter/jump 文件不在默认目录中。

CPU 数据与 FK 检查发现：

- 存储的 Go2 刚体位置与 Go2 FK 最大误差约 `4.97e-7 m`，数据已经绑定 Go2 骨架。
- Go2 大腿约 0.213 m，而 CyberDog2 大腿 0.120 m、小腿约 0.174 m；两节比例不同，不能整体等比缩放。
- 源动作所有关节角在 CyberDog2 硬限位内，但直接套用 root 位姿和关节角后，抽样足底离地约 0.0633～0.1571 m，平均 0.1025 m。关节不越限不代表接触可行。
- 根 body 名从 `base_link` 变为 `trunk`；即使重命名，原 body 位姿和速度仍属于 Go2，不能解决形态差异。

源动作可复用，关节角可作 IK 初值。应先修正目标足轨迹、支撑接触和根高度，在 CyberDog2 模型上解 IK，再用该模型重新计算全部 body 位姿、joint/body 速度，输出 50 Hz NPZ。若改用跨形态的判别特征则是另一项设计，不能声称原 195 维数据已经兼容。

## 其他重定向工具参考

可参考 [amp_go2](https://github.com/ak1raljl/amp_go2) 的关键点重定向流程：`datasets/retarget_kp_motions.py` 构造根姿态和足端目标，再调用 PyBullet IK；`retarget_config_go2.py` 定义模型、关节与缩放。它使用的形态、采样率和坐标约定需要逐项核对。

已有 TXT 示例为 61 维、`FrameDuration=0.01677 s`，root 四元数采用 xyzw；本项目使用 wxyz、50 Hz 和包内 CyberDog2 骨架。因此不能只改扩展名、FPS 标签或 URDF 文件名。应重新建立关节/足端映射、缩放和根足偏移，在 CyberDog2 上检查 IK 与接触，再计算目标刚体位姿和速度。

## AMP 移植边界

需要迁移 AMP env（重置前终态捕获）、特征提取、motion loader、判别器、normalizer、replay buffer、AMP-PPO、runner 和配置；训练/回放入口还需按任务选择环境类与 runner，不能只新增任务注册。建议单独注册 `CyberDog2-AMP-Flat`，保留现有 PPO 基线，不机械叠加固定 0.6 s 步态约束。

参考配置的 200 万 expert transitions cache 约 2.91 GiB，50 万 replay 约 0.73 GiB；3070 首轮应缩小缓存验证入口。先处理站立与低速平地动作，验证足接触、速度、限位、帧率及判别器特征，再决定训练预算。
