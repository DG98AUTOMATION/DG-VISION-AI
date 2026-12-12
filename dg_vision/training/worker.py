"""Background worker for optional Ultralytics training."""
from pathlib import Path

from PySide6.QtCore import QThread, Signal

from dg_vision.training.trainer import train_yolo


class TrainingWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, model_path: str | Path, data_yaml: str | Path, parent=None):
        super().__init__(parent)
        self.model_path = str(model_path)
        self.data_yaml = str(data_yaml)

    def run(self):
        try:
            result = train_yolo(
                self.model_path,
                self.data_yaml,
                epochs=100,
                image_size=640,
                batch=8,
                project=Path(self.data_yaml).parent / "runs",
                name="dg_vision",
                device="cpu",
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))
