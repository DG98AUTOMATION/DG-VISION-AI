import logging
import threading
import time

from PySide6.QtCore import QThread, Signal

from dg_vision.camera.base import CameraBase

log = logging.getLogger(__name__)


class CameraWorker(QThread):
    frame_ready = Signal(object)
    camera_error = Signal(str)

    def __init__(self, camera: CameraBase, parent=None,
                 max_consecutive_failures: int = 50, retry_delay: float = 0.02):
        super().__init__(parent)
        self.camera = camera
        self._stop_event = threading.Event()
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.retry_delay = max(0.0, float(retry_delay))

    def start(self, priority=QThread.Priority.InheritPriority):
        self._stop_event.clear()
        super().start(priority)

    def run(self) -> None:
        failures = 0
        try:
            if not self.camera.open():
                self.camera_error.emit(
                    "Could not open camera. Check the camera index and connection."
                )
                return
            while not self._stop_event.is_set():
                ok, frame = self.camera.read()
                if ok and frame is not None:
                    failures = 0
                    self.frame_ready.emit(frame)
                    time.sleep(0.001)
                else:
                    failures += 1
                    if failures >= self.max_consecutive_failures:
                        self.camera_error.emit(
                            "Camera stream lost: no valid frames received. "
                            "Check the cable, camera power and device index."
                        )
                        break
                    time.sleep(self.retry_delay)
        except Exception as exc:
            log.exception("Camera worker failed")
            self.camera_error.emit(str(exc))
        finally:
            self.camera.close()

    def stop(self, timeout_ms: int = 4000) -> bool:
        self._stop_event.set()
        self.wait(timeout_ms)
        return not self.isRunning()
