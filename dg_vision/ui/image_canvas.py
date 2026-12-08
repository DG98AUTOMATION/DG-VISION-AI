import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget


class ImageCanvas(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 320)
        self.setStyleSheet("background:#171b22;")
        self.image: np.ndarray | None = None
        self.rois = []

    def set_image(self, image: np.ndarray | None) -> None:
        self.image = None if image is None else image.copy()
        self.update()

    def set_rois(self, rois) -> None:
        self.rois = list(rois)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.darkGray)
        if self.image is None:
            painter.setPen(Qt.GlobalColor.white)
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "Open an image or start a camera")
            return
        frame = self.image
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        qimg = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888).copy()
        target = self.rect().adjusted(8, 8, -8, -8)
        scaled = qimg.scaled(target.size(), Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
        x = target.x() + (target.width() - scaled.width()) // 2
        y = target.y() + (target.height() - scaled.height()) // 2
        painter.drawImage(x, y, scaled)
        sx, sy = scaled.width() / w, scaled.height() / h
        painter.setPen(QPen(Qt.GlobalColor.green, 2))
        for roi in self.rois:
            if roi.enabled:
                painter.drawRect(int(x + roi.x * sx), int(y + roi.y * sy),
                                 int(roi.width * sx), int(roi.height * sy))
