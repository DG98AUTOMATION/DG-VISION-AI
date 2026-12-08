import cv2
import numpy as np
from dg_vision.camera.base import CameraBase


class OpenCVCamera(CameraBase):
    def __init__(self, index: int = 0, width: int = 1280, height: int = 720):
        self.index = index
        self.width = width
        self.height = height
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> bool:
        # CAP_DSHOW is preferred on Windows; use the default backend elsewhere.
        if hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture = cap
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.capture is None:
            return False, None
        ok, frame = self.capture.read()
        return (ok, frame if ok else None)

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None
