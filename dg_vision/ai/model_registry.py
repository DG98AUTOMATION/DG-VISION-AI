"""Local ONNX model registry. Models are copied into the application data folder."""
from __future__ import annotations

import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ModelInfo:
    name: str
    model_file: str
    labels_file: str | None = None
    confidence: float = 0.25
    iou_threshold: float = 0.45
    task: str = "object_detection"


class ModelRegistry:
    def __init__(self, folder: str | Path = "models"):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.manifest = self.folder / "models.json"

    def list_models(self) -> list[ModelInfo]:
        if not self.manifest.exists():
            return []
        try:
            data = json.loads(self.manifest.read_text(encoding="utf-8"))
            return [ModelInfo(**item) for item in data]
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Model registry is invalid: {exc}") from exc

    def register(self, model_path: str | Path, name: str | None = None,
                 labels_path: str | Path | None = None,
                 confidence: float = 0.25, iou_threshold: float = 0.45) -> ModelInfo:
        source = Path(model_path)
        if not source.is_file() or source.suffix.lower() != ".onnx":
            raise ValueError("Select an existing .onnx model file")
        if not 0 < confidence < 1 or not 0 < iou_threshold < 1:
            raise ValueError("Confidence and IoU thresholds must be between 0 and 1")
        safe_name = (name or source.stem).strip()
        if not safe_name or any(ch in safe_name for ch in '\\/\0'):
            raise ValueError("Model name is invalid")
        destination = self.folder / f"{safe_name}.onnx"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        labels_file = None
        if labels_path:
            label_source = Path(labels_path)
            if not label_source.is_file():
                raise FileNotFoundError(label_source)
            label_destination = self.folder / f"{safe_name}.labels.txt"
            shutil.copy2(label_source, label_destination)
            labels_file = label_destination.name
        info = ModelInfo(safe_name, destination.name, labels_file,
                         float(confidence), float(iou_threshold))
        models = [m for m in self.list_models() if m.name != safe_name]
        models.append(info)
        self.manifest.write_text(
            json.dumps([asdict(m) for m in models], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return info

    def resolve(self, model: ModelInfo) -> Path:
        path = (self.folder / model.model_file).resolve()
        if path.parent != self.folder.resolve() or not path.is_file():
            raise FileNotFoundError("Registered model file is missing or outside the model folder")
        return path
