"""YOLO-format dataset preparation utilities for Phase 4 training."""
from __future__ import annotations

import json
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass
class DatasetSample:
    sample_id: str
    image_path: Path
    label_path: Path


class DatasetManager:
    IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def __init__(self, root: str | Path, class_names: list[str]):
        self.root = Path(root)
        self.class_names = [str(name).strip() for name in class_names]
        if not self.class_names or any(not name for name in self.class_names):
            raise ValueError("At least one non-empty class name is required")
        self.all_images = self.root / "images" / "all"
        self.all_labels = self.root / "labels" / "all"
        for split in ("all", "train", "val"):
            (self.root / "images" / split).mkdir(parents=True, exist_ok=True)
            (self.root / "labels" / split).mkdir(parents=True, exist_ok=True)

    def validate_label(self, label_path: str | Path) -> int:
        path = Path(label_path)
        lines = path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5:
                raise ValueError(f"{path.name}:{line_number}: expected 5 YOLO fields")
            try:
                class_id = int(fields[0])
                x, y, width, height = map(float, fields[1:])
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid numeric label") from exc
            if not 0 <= class_id < len(self.class_names):
                raise ValueError(f"{path.name}:{line_number}: class id is out of range")
            if not all(0.0 <= value <= 1.0 for value in (x, y, width, height)):
                raise ValueError(f"{path.name}:{line_number}: coordinates must be normalized")
            if width <= 0 or height <= 0 or x - width / 2 < 0 or x + width / 2 > 1:
                raise ValueError(f"{path.name}:{line_number}: invalid bounding-box width or x")
            if y - height / 2 < 0 or y + height / 2 > 1:
                raise ValueError(f"{path.name}:{line_number}: invalid bounding-box y")
        return len([line for line in lines if line.strip()])

    def add_sample(self, image_path: str | Path, label_path: str | Path) -> DatasetSample:
        image = Path(image_path)
        label = Path(label_path)
        if not image.is_file() or image.suffix.lower() not in self.IMAGE_EXTENSIONS:
            raise ValueError("Select an existing supported image file")
        if not label.is_file() or label.suffix.lower() != ".txt":
            raise ValueError("Select the matching YOLO .txt label file")
        if label.stem != image.stem:
            raise ValueError("The YOLO label filename must match the image filename stem")
        self.validate_label(label)
        try:
            with Image.open(image) as source:
                source.verify()
        except Exception as exc:
            raise ValueError(f"Image file is invalid: {image.name}") from exc
        sample_id = re.sub(r"[^\w.-]+", "_", image.stem, flags=re.UNICODE).strip("._")
        sample_id = sample_id or "sample"
        candidate = sample_id
        counter = 1
        while any(self.all_images.glob(f"{candidate}.*")) or (self.all_labels / f"{candidate}.txt").exists():
            candidate = f"{sample_id}_{counter:04d}"
            counter += 1
        image_target = self.all_images / f"{candidate}{image.suffix.lower()}"
        label_target = self.all_labels / f"{candidate}.txt"
        shutil.copy2(image, image_target)
        shutil.copy2(label, label_target)
        return DatasetSample(candidate, image_target, label_target)

    def samples(self) -> list[DatasetSample]:
        result = []
        for image in sorted(self.all_images.iterdir()):
            if image.is_file() and image.suffix.lower() in self.IMAGE_EXTENSIONS:
                label = self.all_labels / f"{image.stem}.txt"
                if label.is_file():
                    result.append(DatasetSample(image.stem, image, label))
        return result

    def create_split(self, validation_ratio: float = 0.2, seed: int = 42) -> dict:
        if not 0.05 <= validation_ratio <= 0.5:
            raise ValueError("validation_ratio must be between 0.05 and 0.5")
        samples = self.samples()
        if len(samples) < 2:
            raise ValueError("At least two labeled images are required for a train/validation split")
        rng = random.Random(seed)
        rng.shuffle(samples)
        val_count = max(1, min(len(samples) - 1, round(len(samples) * validation_ratio)))
        validation = samples[:val_count]
        training = samples[val_count:]
        for split, group in (("train", training), ("val", validation)):
            for folder in (self.root / "images" / split, self.root / "labels" / split):
                for old_file in folder.iterdir():
                    if old_file.is_file():
                        old_file.unlink()
            for sample in group:
                image_target = self.root / "images" / split / sample.image_path.name
                label_target = self.root / "labels" / split / sample.label_path.name
                shutil.copy2(sample.image_path, image_target)
                shutil.copy2(sample.label_path, label_target)
        return {"train": len(training), "val": len(validation)}

    def export_yaml(self, output_path: str | Path | None = None) -> Path:
        target = Path(output_path) if output_path else self.root / "data.yaml"
        payload = {
            "path": str(self.root.resolve()).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "names": {index: name for index, name in enumerate(self.class_names)},
        }
        lines = [
            f"path: {json.dumps(payload['path'], ensure_ascii=False)}",
            f"train: {payload['train']}",
            f"val: {payload['val']}",
            "names:",
        ]
        lines.extend(f"  {index}: {json.dumps(name, ensure_ascii=False)}"
                     for index, name in payload["names"].items())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return target
