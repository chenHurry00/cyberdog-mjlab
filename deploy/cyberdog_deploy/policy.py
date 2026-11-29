"""TensorRT 策略推理。"""

import numpy as np
import pycuda.driver as cuda
import tensorrt as trt


class Policy:
    def __init__(self, engine_path: str) -> None:
        # 创建和释放必须在推理线程内配对，不能依赖主线程的 atexit。
        self.engine = None
        self.context = None
        self.stream = None
        self._logger = None
        self._runtime = None
        self._dev_in = None
        self._dev_out = None
        cuda.init()
        self._cuda_context = cuda.Device(0).make_context()
        try:
            self._load(engine_path)
        except BaseException:
            self.close()
            raise

    def _load(self, engine_path: str) -> None:
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        with open(engine_path, "rb") as f:
            engine = self._runtime.deserialize_cuda_engine(f.read())
        if engine is None:
            raise RuntimeError(f"engine 加载失败: {engine_path}")

        self.engine = engine
        self.context = engine.create_execution_context()
        self.stream = cuda.Stream()

        inputs, outputs = [], []
        for i in range(engine.num_bindings):
            shape = tuple(engine.get_binding_shape(i))
            dtype = trt.nptype(engine.get_binding_dtype(i))
            item = (i, engine.get_binding_name(i), shape, dtype)
            (inputs if engine.binding_is_input(i) else outputs).append(item)
        if len(inputs) != 1 or len(outputs) != 1:
            raise RuntimeError(f"期望单输入单输出，实际 {len(inputs)}/{len(outputs)}")

        self.in_idx, self.in_name, self.in_shape, self.in_dtype = inputs[0]
        self.out_idx, self.out_name, self.out_shape, self.out_dtype = outputs[0]

        self._host_in = np.zeros(self.in_shape, dtype=self.in_dtype)
        self._host_out = np.zeros(self.out_shape, dtype=self.out_dtype)
        self._dev_in = cuda.mem_alloc(self._host_in.nbytes)
        self._dev_out = cuda.mem_alloc(self._host_out.nbytes)

        self._bindings = [0] * engine.num_bindings
        self._bindings[self.in_idx] = int(self._dev_in)
        self._bindings[self.out_idx] = int(self._dev_out)

    def close(self) -> None:
        """在创建策略的线程内释放推理资源，再弹出 CUDA context。"""
        context = self._cuda_context
        if context is None:
            return
        try:
            if self.stream is not None:
                self.stream.synchronize()
        finally:
            try:
                self.context = None
                for name in ("_dev_in", "_dev_out"):
                    allocation = getattr(self, name)
                    if allocation is not None:
                        allocation.free()
                        setattr(self, name, None)
                self.stream = None
                self.engine = None
                self._runtime = None
                self._logger = None
            finally:
                self._cuda_context = None
                try:
                    context.pop()
                finally:
                    context.detach()

    def infer(self, obs: np.ndarray) -> np.ndarray:
        self._host_in[:] = obs.reshape(self.in_shape)
        cuda.memcpy_htod_async(self._dev_in, self._host_in, self.stream)
        self.context.execute_async_v2(
            bindings=self._bindings, stream_handle=self.stream.handle
        )
        cuda.memcpy_dtoh_async(self._host_out, self._dev_out, self.stream)
        self.stream.synchronize()
        return self._host_out.reshape(-1).copy()
