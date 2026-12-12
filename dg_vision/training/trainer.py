"""Optional Ultralytics YOLO training adapter. Requires requirements-ai-training.txt."""
from __future__ import annotations

from pathlib import Path


def train_yolo(model_path: str | Path, data_yaml: str | Path, *,
               epochs: int = 100, image_size: int = 640, batch: int = 8,
               project: str | Path = "runs/train", name: str = "dg_vision",
               device: str = "cpu"):
    model_file = Path(model_path)
    dataset_file = Path(data_yaml)
    if not model_file.is_file():
        raise FileNotFoundError(f"Local model weights/config not found: {model_file}")
    if not dataset_file.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_file}")
    if epochs < 1 or image_size < 32 or image_size % 32:
        raise ValueError("epochs must be positive and image_size must be a multiple of 32")
    if batch < 1:
        raise ValueError("batch must be positive")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Training dependencies are missing. Install requirements-ai-training.txt."
        ) from exc
    model = YOLO(str(model_file))
    return model.train(
        data=str(dataset_file),
        epochs=int(epochs),
        imgsz=int(image_size),
        batch=int(batch),
        project=str(project),
        name=name,
        device=device,
    )
