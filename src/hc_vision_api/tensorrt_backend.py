"""Batch-1 TensorRT segmentation backend for Jetson Orin."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorrt as trt
from cuda.bindings import runtime


class TensorRTBackend:
    def __init__(self, engine_path: Path, confidence: float, image_size: int) -> None:
        self.confidence, self.image_size = confidence, image_size
        with engine_path.open("rb") as stream:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(stream.read())
        self.context = self.engine.create_execution_context()
        self.input_name = next(self._names(trt.TensorIOMode.INPUT))
        self.output_names = list(self._names(trt.TensorIOMode.OUTPUT))
        self.stream = self._check(runtime.cudaStreamCreate())
        self.input_host = self._prepare(np.zeros((image_size, image_size, 3), dtype=np.uint8))[None]
        self.input_device = self._check(runtime.cudaMalloc(self.input_host.nbytes))
        self.output_buffers = []
        self.output_addresses = []
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = np.empty(shape, dtype=dtype)
            device = self._check(runtime.cudaMalloc(host.nbytes))
            self.output_buffers.append(host)
            self.output_addresses.append(device)
        self.context.set_input_shape(self.input_name, self.input_host.shape)
        self.context.set_tensor_address(self.input_name, self.input_device)
        for name, address in zip(self.output_names, self.output_addresses, strict=True):
            self.context.set_tensor_address(name, address)

    def _names(self, mode):
        for index in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(index)
            if self.engine.get_tensor_mode(name) == mode:
                yield name

    @staticmethod
    def _check(result):
        if isinstance(result, tuple):
            error = result[0]
            if int(error) != 0:
                raise RuntimeError(f"CUDA call failed: {error}")
            return result[1] if len(result) > 1 else None
        return result

    def _prepare(self, image: np.ndarray) -> np.ndarray:
        resized = cv2.resize(image, (self.image_size, self.image_size))
        return np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0

    def _run(self, image: np.ndarray) -> list[np.ndarray]:
        tensor = self._prepare(image)[None]
        self._check(runtime.cudaMemcpyAsync(self.input_device, tensor.ctypes.data, tensor.nbytes, runtime.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if not self.context.execute_async_v3(self.stream):
            raise RuntimeError("TensorRT execution failed")
        for host, device in zip(self.output_buffers, self.output_addresses, strict=True):
            self._check(runtime.cudaMemcpyAsync(host.ctypes.data, device, host.nbytes, runtime.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        self._check(runtime.cudaStreamSynchronize(self.stream))
        return self.output_buffers

    def predict(self, image: np.ndarray) -> dict[str, Any]:
        raw = self._run(image)
        return {"predictions": self._decode(raw, image.shape[1], image.shape[0]), "image": {"width": image.shape[1], "height": image.shape[0]}}

    def predict_batch(self, images: list[np.ndarray]) -> list[dict[str, Any]]:
        return [self.predict(image) for image in images]

    def _decode(self, raw: list[np.ndarray], width: int, height: int) -> list[dict[str, Any]]:
        detections = raw[0][0].T
        predictions = []
        for row in detections:
            confidence = float(row[4])
            if confidence < self.confidence:
                continue
            x, y, box_w, box_h = row[:4]
            predictions.append({"x": float(x * width / self.image_size), "y": float(y * height / self.image_size), "width": float(box_w * width / self.image_size), "height": float(box_h * height / self.image_size), "confidence": confidence, "class": "plate", "class_id": 0, "points": []})
        return predictions
