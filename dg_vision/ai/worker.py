"""Background worker for CPU-bound ONNX inference."""
from PySide6.QtCore import QThread, Signal

from dg_vision.ai.inference import OnnxDetectionEngine


class AIInferenceWorker(QThread):
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: OnnxDetectionEngine, image, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.image = image.copy()

    def run(self):
        try:
            self.completed.emit(self.engine.predict(self.image))
        except Exception as exc:
            self.failed.emit(str(exc))
