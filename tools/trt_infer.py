#!/usr/bin/env python3
"""用 Python TensorRT 运行时执行 engine，并与参考输出比对。

依赖：tensorrt、pycuda、numpy（NX 上通过 scripts/provision_cyberdog_nx.sh 准备）

用法（NX 上）：
    python3 tools/trt_infer.py --engine /tmp/policy/policy.engine \
        --input /tmp/policy/policy_input.bin --ref /tmp/policy/policy_ref.bin
"""

import argparse
import time

import numpy as np
import pycuda.autoinit  # noqa: F401  (初始化 CUDA context)
import pycuda.driver as cuda
import tensorrt as trt


def load_engine(path):
    logger = trt.Logger(trt.Logger.WARNING)
    with open(path, "rb") as f:
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise SystemExit(f"engine 加载失败: {path}")
    return engine


def binding_info(engine):
    inputs, outputs = [], []
    for i in range(engine.num_bindings):
        name = engine.get_binding_name(i)
        shape = tuple(engine.get_binding_shape(i))
        dtype = trt.nptype(engine.get_binding_dtype(i))
        item = (i, name, shape, dtype)
        (inputs if engine.binding_is_input(i) else outputs).append(item)
    return inputs, outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="/tmp/policy/policy.engine")
    ap.add_argument("--input", default="/tmp/policy/policy_input.bin")
    ap.add_argument("--ref", default="/tmp/policy/policy_ref.bin")
    ap.add_argument("--iters", type=int, default=1000)
    args = ap.parse_args()

    engine = load_engine(args.engine)
    inputs, outputs = binding_info(engine)
    if len(inputs) != 1 or len(outputs) != 1:
        raise SystemExit(f"期望单输入单输出，实际 {len(inputs)}/{len(outputs)}")

    in_idx, in_name, in_shape, in_dtype = inputs[0]
    out_idx, out_name, out_shape, out_dtype = outputs[0]

    x = np.fromfile(args.input, dtype=in_dtype).reshape(in_shape)
    ref = np.fromfile(args.ref, dtype=out_dtype).reshape(out_shape)

    d_in = cuda.mem_alloc(x.nbytes)
    d_out = cuda.mem_alloc(ref.nbytes)
    cuda.memcpy_htod(d_in, x)

    bindings = [0] * engine.num_bindings
    bindings[in_idx] = int(d_in)
    bindings[out_idx] = int(d_out)

    context = engine.create_execution_context()
    stream = cuda.Stream()

    def infer():
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        stream.synchronize()

    # 预热
    for _ in range(10):
        infer()

    y = np.empty(out_shape, dtype=out_dtype)
    cuda.memcpy_dtoh(y, d_out)

    err = np.abs(y - ref)
    print(f"input  {in_name} {in_shape} {in_dtype.__name__}")
    print(f"output {out_name} {out_shape} {out_dtype.__name__}")
    print(f"max_abs_err = {err.max():.3e}")
    print(f"mean_abs_err = {err.mean():.3e}")
    print("PASS" if err.max() < 1e-3 else "FAIL")

    times = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        infer()
        times.append((time.perf_counter() - t0) * 1e3)

    times = np.asarray(times)
    print(
        f"python latency ms: mean={times.mean():.3f} "
        f"median={np.median(times):.3f} p99={np.percentile(times, 99):.3f} "
        f"max={times.max():.3f}"
    )


if __name__ == "__main__":
    main()
