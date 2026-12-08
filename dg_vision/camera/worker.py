import logging
import time
from PySide6.QtCore import QThread, Signal

from dg_vision.camera.base import CameraBase

log = logging.getLogger(__name__)


class CameraWorker(QThread):
    frame_ready = Signal(object)
    camera_error = Signal(str)

    def __init__(self, camera: CameraBase, parent=None):
        super().__init__(parent)
        self.camera = camera
        self._running = False

    def run(self) -> None:
        self._running = True
        try:
            if not self.camera.open():
                self.camera_error.emit("Could not open camera. Check the camera index and connection.")
                return
            while self._running:
                ok, frame = self.camera.read()
                if ok and frame is not None:
                    self.frame_ready.emit(frame)
                else:
                    time.sleep(0.02)
        except Exception as exc:
            log.exception("Camera worker failed")
            self.camera_error.emit(str(exc))
        finally:
            self.camera.close()

    def stop(self) -> None:
        self._running = False
        self.wait(4000)
