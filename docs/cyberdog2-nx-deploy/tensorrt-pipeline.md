# ONNX → TensorRT 推理链路

## Problem

NX 主控没有 PyTorch，且 JetPack 4.6 的 cp36 aarch64 torch wheel 源已 404。RL 策略需要在 NX 上以低延迟、可预测的节奏推理。TensorRT 8.0.1 与 CUDA 10.2 已就绪，适合作为唯一推理运行时。

## 最小链路实验

```text
x86 训练机（mjlab / Isaac 等）
  └─ 导出 ONNX（固定 obs 维度，opset 待定）
       └─ scp 到 NX
            └─ trtexec 转 FP16 engine
                 └─ Python TensorRT runtime 推理
                      └─ 控制接口（待确认）
```

不在 NX 上安装 torch/onnx/onnxruntime。ONNX 只作为传输格式，转换在 NX 本机完成或直接在 x86 上生成 engine（需同版本 TRT，暂不采用）。

## 约束

| 项 | 约束 |
|---|---|
| TensorRT | 8.0.1，ONNX opset 支持上限待实测；导出先用 opset 11 |
| CUDA | 10.2 |
| Python | 3.6.9（TensorRT 绑定已适配） |
| 精度 | 优先 FP16；数值敏感层可回退 FP32 |
| 功耗 | 当前 15W 6 核（1.42 GHz），20W 模式待评估散热与供电 |
| 实时性 | 内核非 PREEMPT_RT，需实测推理抖动；必要时调 governor / 绑核 |

## Validation

最小端到端验证已于 2026-11-25 在 目标 NX 上完成。

### 流程

```bash
# x86（legged38 环境：torch 2.4.1 + onnx 1.15 + onnxruntime 1.19.2）
python tools/export_policy_onnx.py
# -> artifacts/policy.onnx, policy_input.bin, policy_ref.bin

# 设置自己的 ROBOT_USER / ROBOT_HOST 后传输到 NX
scp artifacts/policy.onnx artifacts/policy_input.bin "${ROBOT_USER}@${ROBOT_HOST}:/tmp/policy/"
trtexec --onnx=/tmp/policy/policy.onnx --fp16 --saveEngine=/tmp/policy/policy.engine
trtexec --loadEngine=/tmp/policy/policy.engine \
        --loadInputs=obs:/tmp/policy/policy_input.bin \
        --exportOutput=/tmp/policy/out.json --iterations=1 --warmUp=0
# 将 out.json 取回后与 policy_ref.bin 比对

# NX：Python TensorRT 运行时（需 pycuda）
python3 tools/trt_infer.py --engine /tmp/policy/policy.engine \
        --input /tmp/policy/policy_input.bin --ref /tmp/policy/policy_ref.bin
```

### 结果

| 项 | 值 |
|---|---|
| 模型 | MLP 48→256→128→12，ELU，opset 11 |
| ONNX 大小 | 185 KB |
| torch vs onnxruntime | max abs err 1.34e-7 |
| engine 构建 | 成功，FP16，`trtexec` PASSED |
| torch vs TensorRT | max abs err **3.40e-4**，mean 1.46e-4 |
| GPU 计算延迟 | mean 0.093 ms，median 0.086 ms，P99 0.299 ms |
| 端到端 Host 延迟 | mean 0.118 ms，median 0.105 ms，P99 0.343 ms |
| 吞吐 | 8072 qps（15W 模式，1000 次迭代） |
| Python TRT（pycuda）数值 | max abs err 3.397e-4，PASS |
| Python TRT（pycuda）延迟 | mean 0.465 ms，median 0.444 ms，P99 1.064 ms，max 2.056 ms |

验收结论：数值误差低于 1e-3 阈值；50 Hz 控制周期下推理耗时占比可忽略。Python 运行时比 `trtexec` 多约 0.35 ms，主要来自 Python 调用与同步开销。

### 未覆盖

- 20W 模式对比（需确认供电，避免电池供电下掉电）
- 含 ROS2/LCM 通信的端到端时延

## 初期控制接口调查

CyberDog 2 的 `/opt/ros2/cyberdog` 提供 `motion_manager`、`motion_action`、`motion_bridge`，通过 ROS2 服务/action 与 LCM 与底层通信。

下列为链路实验初期的问题；后续已通过 LCM 接入关节级控制，当前实现见 [部署架构](deployment-architecture.md)。

- `motion_manager` 是否只暴露高层速度/姿态指令，还是允许关节目标流
- 若只能高层控制，RL 策略的输出空间必须映射为速度指令，而非 12 关节目标
- 控制周期、状态反馈（IMU、关节角、足端力）的获取方式与延迟

此处保留初期调查范围，不作为当前接口尚未实现的结论。

## 风险

| 风险 | 影响 | 应对 |
|---|---|---|
| TRT 8.0.1 不支持策略中的某些 ONNX 算子 | engine 构建失败或精度下降 | 导出时限制算子集；必要时拆子图 |
| 15W 模式 CPU 上限 1.42 GHz | 推理抖动增大 | 评估 20W 模式；绑核；降低推理频率 |
| SD 卡仅用于存放产物 | 读取慢但不影响运行 | engine 放 eMMC 或内存盘，避免每次从 SD 加载 |
| 运控接口不开放关节级 | 策略无法直接部署 | 先做高层速度策略，或评估底层接口可行性 |
