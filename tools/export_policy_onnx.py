#!/usr/bin/env python3
"""导出最小 MLP 策略为 ONNX，并生成基准输入/输出。

用途：验证 x86 训练机 -> CyberDog 2 NX (TensorRT 8.0.1) 的推理链路。
输出文件（默认 artifacts/policy.*）：
  policy.onnx        固定 batch=1 的 MLP
  policy_input.bin   浮点输入，供 trtexec --loadInputs
  policy_ref.bin     参考输出，供数值比对
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden=(256, 128)):
        super().__init__()
        layers = []
        last = obs_dim
        for h in hidden:
            layers += [nn.Linear(last, h), nn.ELU()]
            last = h
        layers.append(nn.Linear(last, act_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="artifacts/policy")
    ap.add_argument("--obs-dim", type=int, default=48)
    ap.add_argument("--act-dim", type=int, default=12)
    ap.add_argument("--opset", type=int, default=11)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = MLPPolicy(args.obs_dim, args.act_dim).eval()
    x = np.random.randn(1, args.obs_dim).astype(np.float32)
    xt = torch.from_numpy(x)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx_path = out.with_suffix(".onnx")

    torch.onnx.export(
        model,
        xt,
        str(onnx_path),
        input_names=["obs"],
        output_names=["action"],
        opset_version=args.opset,
        do_constant_folding=True,
        dynamic_axes=None,
        dynamo=False,
    )

    with torch.no_grad():
        y = model(xt).numpy()

    np.save(out.with_name(out.name + "_input.npy"), x)
    np.save(out.with_name(out.name + "_ref.npy"), y)
    x.tofile(out.with_name(out.name + "_input.bin"))
    y.tofile(out.with_name(out.name + "_ref.bin"))

    print(f"onnx:  {onnx_path}")
    print(f"shape: {x.shape} -> {y.shape}")
    print(f"ref  : {np.array2string(y.ravel()[:6], precision=6)}")

    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime 未安装，跳过 ONNX 数值复核")
        return

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {"obs": x})[0]
    print(f"max|torch-onnx| = {np.abs(y - y_onnx).max():.3e}")


if __name__ == "__main__":
    main()
