"""CPU ONNX inference for YOLOv8-style object detection models.

Models must be exported to ONNX with RGB NCHW input and normalized float pixels.
The engine deliberately does not load remote model files or execute downloaded code.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


@dataclass
class InferenceResult:
    detections: list[Detection]
    inference_ms: float
    image_width: int
    image_height: int


class OnnxDetectionEngine:
    def __init__(self, model_path: str | Path, labels: list[str] | None = None,
                 confidence: float = 0.25, iou_threshold: float = 0.45,
                 session: Any | None = None):
        self.model_path = Path(model_path)
        if not self.model_path.is_file() and session is None:
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        self.confidence = float(confidence)
        self.iou_threshold = float(iou_threshold)
        if not 0 < self.confidence < 1:
            raise ValueError("confidence must be between 0 and 1")
        if not 0 < self.iou_threshold < 1:
            raise ValueError("iou_threshold must be between 0 and 1")
        self.labels = labels or self._load_labels()
        if session is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError(
                    "ONNX Runtime is not installed. Install onnxruntime to use AI inference."
                ) from exc
            session = ort.InferenceSession(
                str(self.model_path), providers=["CPUExecutionProvider"]
            )
        self.session = session
        inputs = self.session.get_inputs()
        if not inputs:
            raise ValueError("ONNX model has no input tensor")
        self.input_name = inputs[0].name
        shape = inputs[0].shape
        self.input_height = int(shape[2]) if isinstance(shape[2], int) else 640
        self.input_width = int(shape[3]) if isinstance(shape[3], int) else 640
        if self.input_height <= 0 or self.input_width <= 0:
            self.input_height = self.input_width = 640
        self.output_names = [item.name for item in self.session.get_outputs()]

    def _load_labels(self) -> list[str]:
        label_file = self.model_path.with_suffix(".labels.txt")
        if label_file.is_file():
            return [line.strip() for line in label_file.read_text(encoding="utf-8").splitlines()]
        return []

    def _preprocess(self, image: np.ndarray):
        height, width = image.shape[:2]
        scale = min(self.input_width / width, self.input_height / height)
        resized_w, resized_h = int(round(width * scale)), int(round(height * scale))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_height, self.input_width, 3), 114, dtype=np.uint8)
        pad_x = (self.input_width - resized_w) // 2
        pad_y = (self.input_height - resized_h) // 2
        canvas[pad_y:pad_y + resized_h, pad_x:pad_x + resized_w] = resized
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        tensor = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        return tensor, scale, pad_x, pad_y, width, height

    def predict(self, image: np.ndarray) -> InferenceResult:
        import time

        if image is None or image.size == 0 or image.ndim not in (2, 3):
            raise ValueError("Input image is empty or invalid")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.shape[2] != 3:
            raise ValueError("Input image must have 1 or 3 channels")
        tensor, scale, pad_x, pad_y, width, height = self._preprocess(image)
        started = time.perf_counter()
        outputs = self.session.run(self.output_names or None, {self.input_name: tensor})
        elapsed = (time.perf_counter() - started) * 1000.0
        if not outputs:
            raise ValueError("ONNX model returned no outputs")
        detections = self._decode(outputs[0], scale, pad_x, pad_y, width, height)
        return InferenceResult(detections, elapsed, width, height)

    def _decode(self, output: np.ndarray, scale: float, pad_x: int, pad_y: int,
                width: int, height: int) -> list[Detection]:
        values = np.asarray(output)
        values = np.squeeze(values)
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.ndim != 2:
            raise ValueError(f"Unsupported detection output shape: {output.shape}")
        # YOLOv8 exports are commonly [4+classes, anchors]; transpose to [anchors, attrs].
        if values.shape[0] < values.shape[1] and values.shape[0] >= 5:
            values = values.T
        if values.shape[1] < 5:
            raise ValueError(f"Unsupported detection output shape: {output.shape}")
        boxes = []
        scores = []
        class_ids = []
        for row in values:
            class_scores = row[4:]
            if class_scores.size == 0:
                continue
            class_id = int(np.argmax(class_scores))
            score = float(class_scores[class_id])
            if score < self.confidence:
                continue
            cx, cy, bw, bh = [float(v) for v in row[:4]]
            x1 = int(round((cx - bw / 2 - pad_x) / scale))
            y1 = int(round((cy - bh / 2 - pad_y) / scale))
            x2 = int(round((cx + bw / 2 - pad_x) / scale))
            y2 = int(round((cy + bh / 2 - pad_y) / scale))
            x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
            y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            class_ids.append(class_id)
        indices = cv2.dnn.NMSBoxes(boxes, scores, self.confidence, self.iou_threshold)
        results = []
        for index in np.asarray(indices).reshape(-1) if len(indices) else []:
            i = int(index)
            class_id = class_ids[i]
            label = self.labels[class_id] if class_id < len(self.labels) else f"class_{class_id}"
            x, y, w, h = boxes[i]
            results.append(Detection(class_id, label, scores[i], x, y, x + w, y + h))
        return results


def annotate_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    output = image.copy()
    for item in detections:
        cv2.rectangle(output, (item.x1, item.y1), (item.x2, item.y2), (0, 220, 80), 2)
        caption = f"{item.label} {item.confidence:.2f}"
        y = max(18, item.y1 - 6)
        cv2.putText(output, caption, (item.x1, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 220, 80), 2, cv2.LINE_AA)
    return output
